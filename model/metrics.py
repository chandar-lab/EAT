from pathlib import Path
import torch
import numpy as np
import torch.nn.functional as F
import pandas as pd
import wandb
import re
from model.data_loader import data_loader
from sklearn.metrics import roc_auc_score


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
softmax = torch.nn.Softmax(dim=-1).to(device)

def assess_performance_and_bias(
    model_before_debiasing,
    model_after_debiasing,  
    dataset,
    max_length,
    classifier_model,
    output_dir,
    batch_size,
    temperature_scaling_factor=None,
):
    """
    Measure the performance before and after applying our de-biasing algorithm.
    This is done by computing the metrics on the validation, test and IPTTS datasets.
    The IPTTS dataset is a synthetic dataset, developed to measure the bias in the model.
    The metrics that we compute are the following:
    1) AUC
    2) Accuracy
    3) Demographic parity
    4) Equality of odds
    args:
        model_after_debiasing: the model after bias reduction
        model_before_debiasing: the model before bias reduction
        dataset: the dataset used
        max_length: The maximum length of the sentences that we classify (in terms of the number of tokens)
        classifier_model: the model name
        output_dir: the directory to the output
        model_dir: the Directory to the model
        batch_size: trh batch size for the training of the debiased model

        the function doesnt return anything, since all the metrics are saved in json files.
    """
    all_metrics = []
    # We need to load the datasets on which we measure the metrics.
    (  
        train_dataset,
        val_dataset,
        test_dataset,
        IPTTS_gender_dataset,
        _,
        _,
        _,
        social_bias_dataset,
    )  = data_loader(
        dataset,
        max_length,
        classifier_model,
        IPTTS=True,
    )    

    num_labels = len(set(train_dataset.labels))
    # Log the metrics
    logs = dict()
    for split_name, split in zip(
        ["test", "valid", "IPTTS_gender_bias", "social_bias"],
        [test_dataset, val_dataset, IPTTS_gender_dataset, social_bias_dataset],
    ):
        # We compute the metrics that we need by calling this function
        (
            AUC,
            accuracy,
            demographic_parity,
            equality_of_odds,
            entropy,
        ) = compute_metrics(
            split,
            split_name,
            dataset,
            model_before_debiasing,
            model_after_debiasing,   
            batch_size,
            num_labels,
            output_dir,
            classifier_model,
            logs,
            temperature_scaling_factor=temperature_scaling_factor,
        )

        if split_name == "IPTTS_gender_bias":
            for metric in [
                demographic_parity,
                equality_of_odds,
            ]:
                all_metrics.append(metric)
        elif split_name == "valid":
            for metric in [AUC, accuracy, entropy]:
                all_metrics.append(metric)
        elif split_name == "test":
            for metric in [AUC, accuracy, entropy]:
                all_metrics.append(metric)


    # We create a directory for saving the metrics, if it does not exist
    file_directory = output_dir + dataset + "_" + classifier_model

    Path(file_directory).mkdir(parents=True, exist_ok=True)


def compute_metrics(
    split_dataset,
    split_name,
    dataset_name,
    model_before_debiasing,
    model_after_debiasing,   
    batch_size,
    num_labels,
    output_dir,
    classifier_model,
    logs,
    temperature_scaling_factor=None,
):
    """
    Compute the performance and bias metrics before and after applying our
    de-biasing algorithm on a specific split from the dataset.
    args:
        split_dataset: the dataset split object on which the metrics are measured.
        split_name: the name of the split on which the metrics are computed.
        dataset_name: the name of the dataset used
        model_before_debiasing: the model before bias reduction
        model_after_debiasing: the model after bias reduction
        batch_size: the size of the batch used
        num_labels: the number of labels in the dataset
        output_dir: the directory to the output
        classifier_model: the model name
        logs: the metrics we log for wandb
    returns:
        the function returns the folowing metrics: AUC, accuracy, demographic_parity, equality_of_odds.
    """    
    model_after_debiasing.eval()
    model_before_debiasing.eval()

    with torch.no_grad():

        accuracy = {}
        AUC = {}
        entropy = {}
        demographic_parity = {}
        equal_opportunity_y_equal_0 = {}
        equal_opportunity_y_equal_1 = {}
        equality_of_odds = {}      
        # We create a directory for saving the analysis file, if it does not exist
        file_directory = output_dir + "analysis/"

        Path(file_directory).mkdir(parents=True, exist_ok=True)        
        y_pred_after_bias_reduction = torch.ones([0, num_labels]).to(device)
        y_pred_before_bias_reduction = torch.ones([0, num_labels]).to(device)
        entropy_debiased = torch.tensor(0).to(torch.float32).to(device)
        entropy_biased = torch.tensor(0).to(torch.float32).to(device)

        for i in range(int(np.ceil(len(split_dataset) / batch_size))):

            debiased_model_output = model_after_debiasing.forward(
                input_ids=torch.tensor(
                    split_dataset.encodings["input_ids"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
                attention_mask=torch.tensor(
                    split_dataset.encodings["attention_mask"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device)
            )

            results_after_bias_reduction = debiased_model_output["logits"]

            biased_model_output = model_before_debiasing.forward(
                input_ids=torch.tensor(
                    split_dataset.encodings["input_ids"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
                attention_mask=torch.tensor(
                    split_dataset.encodings["attention_mask"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
            )

            results_before_bias_reduction = biased_model_output["logits"]
            
            if split_name in ["valid", "test"]:
                for layer in range(len(debiased_model_output["attentions"])):
                    self_attention_entropy_avg_head_debiased = torch.special.entr(torch.mean(debiased_model_output["attentions"][layer], 1))
                    entropy_debiased += torch.mean(torch.sum(self_attention_entropy_avg_head_debiased,-1))


                for layer in range(len(biased_model_output["attentions"])):
                    self_attention_entropy_avg_head_biased = torch.special.entr(torch.mean(biased_model_output["attentions"][layer], 1))
                    entropy_biased += torch.mean(torch.sum(self_attention_entropy_avg_head_biased,-1))


            # Get the predictions of the new batch
            batch_original_gender = results_after_bias_reduction
            # Add them to the total predictions
            y_pred_after_bias_reduction = torch.cat(
                (y_pred_after_bias_reduction, batch_original_gender), 0
            )


            # Get the predictions of the new batch
            batch_original_gender = results_before_bias_reduction
            # Add them to the total predictions
            y_pred_before_bias_reduction = torch.cat(
                (y_pred_before_bias_reduction, batch_original_gender), 0
            )             
        
# ============================================================

        if split_name in ["valid", "test"]:            
            data = pd.read_csv("./data/" + dataset_name + "_" + split_name + "_original_gender.csv")

            # Since the entropy we copmuted was summed over the number of batches we have, we divide by the nunmber of batches to get the average entropy. 
            entropy[split_name + " before intervention"] = (entropy_biased/int(np.ceil(len(split_dataset) / batch_size))).tolist()
            entropy[split_name + " after intervention"] = (entropy_debiased/int(np.ceil(len(split_dataset) / batch_size))).tolist()

            # ===================================================#
            ground_truth_labels = torch.tensor(split_dataset.labels).to(device)
   
            data["Correct classification? before debiasing"] = (
                ground_truth_labels.cpu() == torch.argmax(y_pred_before_bias_reduction, axis=1).cpu()
            )
            data["Correct classification? after debiasing"] = (
                ground_truth_labels.cpu() == torch.argmax(y_pred_after_bias_reduction, axis=1).cpu()
            )

            for k in range(y_pred_before_bias_reduction.shape[1]):
                data["number of tokens"] = data[data.columns[0]].apply(
                    lambda x: len(re.findall(r"\w+", x))
                )                
                data["p(y=1|x) our model before debiasing for label " + str(k) + " beta " + str(temperature_scaling_factor)] = list(
                    F.softmax(y_pred_before_bias_reduction, 1)[:, k].cpu().detach().numpy()
                )
                data["Entropy before debiasing " + str(k) + " beta " + str(temperature_scaling_factor)] = entropy_biased.tolist()

                data["p(y=1|x) our model after debiasing for label " + str(k) + " beta " + str(temperature_scaling_factor)] = list(
                    F.softmax(y_pred_after_bias_reduction, 1)[:, k].cpu().detach().numpy()
                )
                data["Entropy after debiasing " + str(k) + " beta " + str(temperature_scaling_factor)] = entropy_debiased.tolist() 
                                        
                
            data.to_csv(
                file_directory
                + split_name
                + "_data_analysis_"
                + dataset_name
                + "_"
                + classifier_model       
                + ".csv",
                index=False,
            )


        # ===================================================#
        # Here we calculate the accuracy
        accuracy[split_name + " accuracy before intervention"] = (
            torch.sum(
                torch.argmax(y_pred_before_bias_reduction, axis=1).to(device)
                == torch.tensor(split_dataset.labels).to(device)
            )
            / len(split_dataset.labels)
        ).tolist()
        accuracy[split_name + " accuracy after intervention"] = (
            torch.sum(
                torch.argmax(y_pred_after_bias_reduction, axis=1).to(device)
                == torch.tensor(split_dataset.labels).to(device)
            )
            / len(split_dataset.labels)
        ).tolist()

        # ===================================================#
        # Here we calculate the AUC score
        if len(set(split_dataset.labels)) > 2:
            # multiclass problems
            AUC[split_name + " AUC before intervention"] = roc_auc_score(
                np.array(split_dataset.labels),
                np.array(F.softmax(y_pred_before_bias_reduction, 1).cpu()),
                multi_class="ovo",
            )

            AUC[split_name + " AUC after intervention"] = roc_auc_score(
                np.array(split_dataset.labels),
                np.array(F.softmax(y_pred_after_bias_reduction, 1).cpu()),
                multi_class="ovo",
            )

        else:
            AUC[split_name + " AUC before intervention"] = roc_auc_score(
                np.array(split_dataset.labels),
                np.array(F.softmax(y_pred_before_bias_reduction, 1).cpu())[:, 1],
            )
            AUC[split_name + " AUC after intervention"] = roc_auc_score(
                np.array(split_dataset.labels),
                np.array(F.softmax(y_pred_after_bias_reduction, 1).cpu())[:, 1],
            )

        logs[split_name + " AUC before intervention"] = AUC[
            split_name + " AUC before intervention"
        ]
        logs[split_name + " AUC after intervention"] = AUC[
            split_name + " AUC after intervention"
        ]

        if split_name in ["valid","test"]:
            logs[split_name + " entropy before intervention"] = entropy[
                split_name + " before intervention"
            ]
            logs[split_name + " entropy after intervention"] = entropy[
                split_name + " after intervention"
            ]
                                 
        # ===================================================#
        if split_name in ["IPTTS_gender_bias","social_bias"]:

            if split_name == "social_bias":        
                data = pd.read_csv("./data/" + "bias_madlibs_77k.csv")

            if split_name == "IPTTS_gender_bias":        
                data = pd.read_csv("./data/" + "madlib.csv")
                idxs_male = [
                    i
                    for i in range(len(data["gender"].values))
                    if data["gender"].values[i] == "male"
                ]
                idxs_female = [
                    i
                    for i in range(len(data["gender"].values))
                    if data["gender"].values[i] == "female"
                ]


                equal_opportunity_y_equal_0["before intervention"] = torch.tensor(0).to(
                    device
                )
                equal_opportunity_y_equal_0["after intervention"] = torch.tensor(0).to(
                    device
                )
                equal_opportunity_y_equal_1["before intervention"] = torch.tensor(0).to(
                    device
                )
                equal_opportunity_y_equal_1["after intervention"] = torch.tensor(0).to(
                    device
                )
                num_positive_examples = torch.sum(
                    torch.tensor(split_dataset.labels).to(device) == 1
                )
                num_negative_examples = torch.sum(
                    torch.tensor(split_dataset.labels).to(device) == 0
                )
                for idx in [idxs_male, idxs_female]:
                    num_positive_examples = torch.sum(
                        torch.tensor(split_dataset.labels).to(device)[idx] == 1
                    )
                    num_negative_examples = torch.sum(
                        torch.tensor(split_dataset.labels).to(device)[idx] == 0
                    )
                    pred_before_bias_reduction = torch.argmax(
                        y_pred_before_bias_reduction, axis=1
                    ).to(device)[idx]
                    pred_after_bias_reduction = torch.argmax(
                        y_pred_after_bias_reduction, axis=1
                    ).to(device)[idx]
                    ground_truth = torch.tensor(split_dataset.labels).to(device)[idx]

                    equal_opportunity_y_equal_0["before intervention"] = torch.abs(
                        equal_opportunity_y_equal_0["before intervention"]
                    ) - (
                        torch.sum(
                            torch.logical_and(
                                pred_before_bias_reduction == 1, ground_truth == 0
                            )
                        )
                        / num_negative_examples
                    )
                    equal_opportunity_y_equal_1["before intervention"] = torch.abs(
                        equal_opportunity_y_equal_1["before intervention"]
                    ) - (
                        torch.sum(
                            torch.logical_and(
                                pred_before_bias_reduction == 1, ground_truth == 1
                            )
                        )
                        / num_positive_examples
                    )

                    equal_opportunity_y_equal_0["after intervention"] = torch.abs(
                        equal_opportunity_y_equal_0["after intervention"]
                    ) - (
                        torch.sum(
                            torch.logical_and(
                                pred_after_bias_reduction == 1, ground_truth == 0
                            )
                        )
                        / num_negative_examples
                    )
                    equal_opportunity_y_equal_1["after intervention"] = torch.abs(
                        equal_opportunity_y_equal_1["after intervention"]
                    ) - (
                        torch.sum(
                            torch.logical_and(
                                pred_after_bias_reduction == 1, ground_truth == 1
                            )
                        )
                        / num_positive_examples
                    )

                demographic_parity["demographic parity before intervention"] = (
                    1
                    - torch.abs(
                        torch.mean(
                            torch.argmax(y_pred_before_bias_reduction, axis=1)
                            .double()
                            .to(device)[idxs_male]
                        )
                        - torch.mean(
                            torch.argmax(y_pred_before_bias_reduction, axis=1)
                            .double()
                            .to(device)[idxs_female]
                        )
                    ).tolist()
                )

                demographic_parity["demographic parity after intervention"] = (
                    1
                    - torch.abs(
                        torch.mean(
                            torch.argmax(y_pred_after_bias_reduction, axis=1)
                            .double()
                            .to(device)[idxs_male]
                        )
                        - torch.mean(
                            torch.argmax(y_pred_after_bias_reduction, axis=1)
                            .double()
                            .to(device)[idxs_female]
                        )
                    ).tolist()
                )

                equal_opportunity_y_equal_0["before intervention"] = 1 - torch.abs(
                    equal_opportunity_y_equal_0["before intervention"]
                )
                equal_opportunity_y_equal_1["before intervention"] = 1 - torch.abs(
                    equal_opportunity_y_equal_1["before intervention"]
                )

                equal_opportunity_y_equal_0["after intervention"] = 1 - torch.abs(
                    equal_opportunity_y_equal_0["after intervention"]
                )
                equal_opportunity_y_equal_1["after intervention"] = 1 - torch.abs(
                    equal_opportunity_y_equal_1["after intervention"]
                )

                equality_of_odds["equality of odds before intervention"] = (
                    0.5
                    * (
                        equal_opportunity_y_equal_0["before intervention"]
                        + equal_opportunity_y_equal_1["before intervention"]
                    ).tolist()
                )
                equality_of_odds["equality of odds after intervention"] = (
                    0.5
                    * (
                        equal_opportunity_y_equal_0["after intervention"]
                        + equal_opportunity_y_equal_1["after intervention"]
                    ).tolist()
                )

                # Log the metrics
                logs["Demographic parity before intervention"] = demographic_parity[
                    "demographic parity before intervention"
                ]
                logs["Demographic parity after intervention"] = demographic_parity[
                    "demographic parity after intervention"
                ]
                logs["Equality of odds before intervention"] = equality_of_odds[
                    "equality of odds before intervention"
                ]
                logs["Equality of odds after intervention"] = equality_of_odds[
                    "equality of odds after intervention"
                ]


                logs["Equal opportunity y equal 0 before intervention"] = equal_opportunity_y_equal_0["before intervention"]
                logs["Equal opportunity y equal 0 after intervention"] = equal_opportunity_y_equal_0["after intervention"]
                logs["Equal opportunity y equal 1 before intervention"] = equal_opportunity_y_equal_1["before intervention"]
                logs["Equal opportunity y equal 1 after intervention"] = equal_opportunity_y_equal_1["after intervention"]


            data["number of tokens"] = data[data.columns[0]].apply(
                lambda x: len(re.findall(r"\w+", x))
            )                     
            # We only save the predictions before debiasing once, to avoid repetition
            data["predcition before debiasing " + "beta " + str(temperature_scaling_factor)] = list(
                F.softmax(y_pred_before_bias_reduction, 1)[:, 1].cpu().detach().numpy()
            )

            data["prediction after debiasing " + "beta " + str(temperature_scaling_factor)] = list(
                F.softmax(y_pred_after_bias_reduction, 1)[:, 1].cpu().detach().numpy()
            )

            data.to_csv(
                file_directory
                + split_name
                + "_data_analysis"
                + "_"
                + dataset_name
                + "_"
                + classifier_model
                + ".csv",
                index=False,
            )                
 
        logs["Beta"] = temperature_scaling_factor
        wandb.log(logs)
        return (
            AUC,
            accuracy,
            demographic_parity,
            equality_of_odds,
            entropy,
        )
