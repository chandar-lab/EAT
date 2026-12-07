# Main script for gathering args.
import zipfile
import wandb
import copy
import math
import copy
import torch
import os
import numpy as np
from pathlib import Path
from argparse import ArgumentParser
from model.data_loader import data_loader
from model.metrics import assess_performance_and_bias
from model.classifier import train_classifier
from model.cross_entropy_weighted import CrossEntropyLoss
from model.critic import Critic
from transformers import BertForSequenceClassification, RobertaForSequenceClassification
from transformers import BertTokenizer, RobertaTokenizer
from skopt import gbrt_minimize
from skopt.space import Real
from torch.optim import Adam


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
softmax = torch.nn.Softmax(dim=0).to(device)


def parse_args():
    """Parses the command line arguments."""
    parser = ArgumentParser()
    # choosing between our work and the baselines
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="The seed that we are running. We normally run every experiment for 5 seeds.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=4e-6,
        help="learning rate for all the models used except the critic and predictive models in the adversarial fine-tuning, which have different learning rates",
    )
    parser.add_argument(
        "--learning_rate_critic_model",
        type=float,
        default=0.01,
        help="learning rate for the critic model in the adversarial finetuning",
    )
    parser.add_argument(
        "--learning_rate_predictive_model",
        type=float,
        default=5e-7,
        help="learning rate for the predictive model in the adversarial finetuning",
    )
    parser.add_argument(
        "--epsilon_critic_model_loss",
        type=float,
        default=0.01,
        help="the maximum alloweable difference between the ground truth fairness and the fairness predicted by the critic model",
    )
    parser.add_argument(
        "--classifier_model",
        choices=[
            "bert-base-cased",
            "bert-base-uncased",
            "bert-large-cased",
            "bert-large-uncased",
            "roberta-base",
            "distilroberta-base",
            "distilbert-base-cased",
            "distilbert-base-uncased",
        ],
        default="bert-base-uncased",
        help="Type of classifier used",
    )
    parser.add_argument(
        "--dataset",
        choices=["Jigsaw", "Wiki", "Twitter", "Bahar", "IMDB"],
        default="Twitter",
        help="Type of dataset used",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=15,
        help="Number of epochs that we train the classifier for.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
        help="Batch size for the classifier.",
    )
    parser.add_argument(
        "--batch_size_adversarial",
        type=int,
        default=64,
        help="Batch size for the classifier.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=100,
        help="The maximum length of the sentences that we classify (in terms of the number of tokens)",
    )
    parser.add_argument(
        "--model_checkpoint_path",
        default="./saved_models/checkpoint-",
        help="Path to the saved classifier checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        default="output/",
        help="Directory to the output",
    )
    parser.add_argument(
        "--model_dir",
        default="saved_models/",
        help="Directory to saved models",
    )
    parser.add_argument(
        "--use_wandb",
        type=bool,
        default=False,
        help="Whether or not to use wandb to visualize the results",
    )
    parser.add_argument(
        "--scaled_weights",
        choices=[
            ".attention.self.key",
            ".attention.output.LayerNorm",
            ".attention.self.query",
            ".attention.self.value",
        ],
        default=".attention.self.query",
        help="The set of weights in the attention layer that undergo scaling.",
    )
    parser.add_argument(
        "--intraprocessing_method",
        choices=[
            "temperature_scaling",
            "random_perturbation",
            "layerwise_optimization",
            "adversarial_finetuning",
            None,
        ],
        default=None,
        help="Type of intraprocessing debiasing method applied.",
    )
    parser.add_argument(
        "--random_perturbation_trials",
        type=int,
        default=4,
        help="Number of iterations for the random perturbation to choose the best based on the validation data, as the original paper https://proceedings.neurips.cc/paper/2020/file/1d8d70dddf147d2d92a634817f01b239-Paper.pdf",
    )
    parser.add_argument(
        "--adversarial_finetuning_trials",
        type=int,
        default=5,
        help="Number of iterations for the adversarial finetuning to choose the best based on the validation data, as the original paper https://proceedings.neurips.cc/paper/2020/file/1d8d70dddf147d2d92a634817f01b239-Paper.pdf",
    )
    parser.add_argument(
        "--gbrt_last_k_weights",
        type=int,
        default=15,
        help="The number of blocks that the gbrt optimization works on. The are defined to be the last k blocks in the model architechture",
    )
    parser.add_argument(
        "--gbrt_calls",
        type=int,
        default=10,
        help="Number of of calls for the gradient-boosted regression trees optimizer as in http://luthuli.cs.uiuc.edu/~daf/courses/Optimization/Papers/2699986.pdf.",
    )
    parser.add_argument(
        "--random_perturbation_mean",
        type=float,
        default=1,
        help="The mean of the noise in the random perturbation, as the original paper https://proceedings.neurips.cc/paper/2020/file/1d8d70dddf147d2d92a634817f01b239-Paper.pdf",
    )
    parser.add_argument(
        "--random_perturbation_std",
        type=float,
        default=0.1,
        help="The standard deviation of the noise in the random perturbation, as the original paper https://proceedings.neurips.cc/paper/2020/file/1d8d70dddf147d2d92a634817f01b239-Paper.pdf",
    )
    parser.add_argument(
        "--debiasing_method",
        choices=[
            "instance_weighting",
            "data_augmentation",
            "data_substitution",
            "entropy_maximization",
            "gender_blindness",
            None,
        ],
        default=None,
        help="Type of pre-processing/in-processing method used for debiasing",
    )
    parser.add_argument(
        "--analyze_attention",
        type=bool,
        default=True,
        help="Whether or not to analyze the attention map",
    )
    parser.add_argument(
        "--load_trained_model",
        type=bool,
        default=False,
        help="Whether or not to load trained models with and without bias mitigation in pre-processing and in-processing",
    )
    parser.add_argument(
        "--analyze_hidden_states",
        type=bool,
        default=False,
        help="Whether or not to compute the output of the hidden states",
    )
    parser.add_argument(
        "--reg_coeff",
        type=float,
        default=None,
        help="Scaling coefficient to be multiplied with the attention weights, which is referred to as beta in the ACL submission.",
    )
    parser.add_argument(
        "--alpha_entropy_maximization",
        type=float,
        default=None,
        help="Hyperparameter to control the weight given to the auxiliary loss in entropy maximization",
    )
    parser.add_argument(
        "--lambda_adversarial_finetuning",
        type=float,
        default=None,
        help="Hyperparameter to control the weight given to the auxiliary loss in adversarial finetuning",
    )
    parser.add_argument(
        "--data_substitution_ratio",
        type=float,
        default=0.5,
        help="The ratio of the dataset examples that are flipped in data substitution. It is set to 0.5 in the original CDS paper",
    )
    parser.add_argument(
        "--data_augmentation_ratio",
        type=float,
        default=1,
        help="The ratio of the dataset examples that are flipped in data augmentation. It is set to 1 in the original CDA paper",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with zipfile.ZipFile("./bias_datasets.zip", "r") as zip_ref:
        zip_ref.extractall("./data")

    if args.seed != None:
        my_seed = args.seed
    else:
        my_seed = np.random.randint(10000, size=1)[0]

    if args.use_wandb:
        wandb_mode = "online"
    else:
        wandb_mode = "offline"

    wandb.init(
        name=str(args.dataset),
        project="Modulating Attention for Fairness",
        config=args,
        mode=wandb_mode,
    )

    (
        train_dataset,
        val_dataset,
        test_dataset,
        IPTTS_all_dataset,
        IPTTS_valid_dataset,
        idxs_male,
        idxs_female,
        _,
    ) = data_loader(
        args.dataset,
        args.max_length,
        args.classifier_model,
        IPTTS=True,
    )
    # The idxs_male and idxs_female represent the location of the examples that refer to males and females in the validation dataset.

    model_dir = args.model_dir
    output_dir = args.output_dir

    output_dir = (
        output_dir
        + "/"
        + str(args.debiasing_method)
        + "_"
        + str(args.intraprocessing_method)
        + "/"
        + "beta_"
        + str(args.reg_coeff)
        + "_alpha_"
        + str(args.alpha_entropy_maximization)
        + "_lambda_"
        + str(args.lambda_adversarial_finetuning)
        + "/"
    )
    model_dir = (
        model_dir
        + "/"
        + str(args.debiasing_method)
        + "_"
        + str(args.intraprocessing_method)
        + "/"
        + "beta_"
        + str(args.reg_coeff)
        + "_alpha_"
        + str(args.alpha_entropy_maximization)
        + "_lambda_"
        + str(args.lambda_adversarial_finetuning)
        + "/"
    )

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    model_name = args.classifier_model

    if args.classifier_model in [
        "bert-base-cased",
        "bert-large-cased",
        "distilbert-base-cased",
        "bert-base-uncased",
        "bert-large-uncased",
        "distilbert-base-uncased",
    ]:
        huggingface_model = BertForSequenceClassification
        model_type = "bert"
        tokenizer = BertTokenizer.from_pretrained(
            "./saved_models/cached_tokenizers/" + model_name
        )
    elif args.classifier_model in ["roberta-base", "distilroberta-base"]:
        huggingface_model = RobertaForSequenceClassification
        model_type = "roberta"
        tokenizer = RobertaTokenizer.from_pretrained(
            "./saved_models/cached_tokenizers/" + model_name
        )

    model_original = huggingface_model.from_pretrained(
        "./saved_models/cached_models/" + model_name,
        output_attentions=args.analyze_attention,
        output_hidden_states=args.analyze_hidden_states,
        num_labels=len(set(train_dataset.labels)),
    ).to(device)

    model_modified = copy.deepcopy(model_original)

    # We create a directory for saving the metrics, if it does not exist
    file_directory = output_dir + "analysis/"

    Path(file_directory).mkdir(parents=True, exist_ok=True)

    if args.load_trained_model == False:
        model_original = train_classifier(
            model_original,
            args.dataset,
            args.max_length,
            args.classifier_model,
            int(args.batch_size / 8),
            model_dir,
            args.num_epochs,
            args.learning_rate,
            args.use_wandb,
            output_attentions=args.analyze_attention,
            output_hidden_states=args.analyze_hidden_states,
            alpha_entropy_maximization=args.alpha_entropy_maximization,
            apply_instance_weighting=(args.debiasing_method == "instance_weighting"),
            apply_gender_blindness=(args.debiasing_method == "gender_blindness"),
            apply_entropy_maximization=(
                args.debiasing_method == "entropy_maximization"
            ),
            apply_data_augmentation=(args.debiasing_method == "data_augmentation"),
            apply_data_substitution=(args.debiasing_method == "data_substitution"),
            data_augmentation_ratio=args.data_augmentation_ratio,
            data_substitution_ratio=args.data_substitution_ratio,
        )
    else:
        model_dir_without_intraprocessing = (
            args.model_dir
            + "/"
            + str(args.debiasing_method)
            + "_None"
            + "/"
            + "beta_None"
            + "_alpha_"
            + str(args.alpha_entropy_maximization)
            + "_lambda_None"
            + "/"
        )

        model_original.load_state_dict(
            torch.load(
                model_dir_without_intraprocessing
                + args.classifier_model
                + "_"
                + args.dataset
                + "_original.pt",
                map_location=device,
            )
        )
    #
    # save the debiased model
    torch.save(
        model_original.state_dict(),
        model_dir + args.classifier_model + "_" + args.dataset + "_original.pt",
    )
    model_modified.load_state_dict(
        torch.load(
            model_dir + args.classifier_model + "_" + args.dataset + "_original.pt",
            map_location=device,
        )
    )

    if args.intraprocessing_method == "temperature_scaling":
        model_modified.load_state_dict(
            torch.load(
                model_dir + args.classifier_model + "_" + args.dataset + "_original.pt",
                map_location=device,
            )
        )

        for layer_id in range(model_original.config.num_hidden_layers):
            for name, para in model_modified.named_parameters():
                if (
                    model_type + ".encoder.layer." + str(layer_id) + args.scaled_weights
                    in name
                ):
                    para.data *= args.reg_coeff

        assess_performance_and_bias(
            model_original,
            model_modified,
            args.dataset,
            args.max_length,
            args.classifier_model,
            output_dir,
            args.batch_size,
            temperature_scaling_factor=args.reg_coeff,
        )

    elif args.intraprocessing_method == "random_perturbation":
        best_DP = torch.tensor(0).to(torch.float32).to(device)
        for i in range(args.random_perturbation_trials):
            y_pred_after_bias_reduction = torch.ones(
                [
                    0,
                    len(set(train_dataset.labels)),
                ]
            ).to(device)
            for name, para in model_modified.named_parameters():
                para.data *= (
                    torch.randn_like(para) * args.random_perturbation_std
                    + args.random_perturbation_mean
                )

            DP = torch.tensor(0).to(torch.float32).to(device)
            model_modified.eval()
            for batch_index in range(
                int(np.ceil(len(IPTTS_valid_dataset) / (args.batch_size)))
            ):
                with torch.no_grad():
                    results_original_gender = model_modified.forward(
                        input_ids=torch.tensor(
                            IPTTS_valid_dataset.encodings["input_ids"][
                                batch_index
                                * (args.batch_size) : (batch_index + 1)
                                * (args.batch_size)
                            ]
                        ).to(device),
                        attention_mask=torch.tensor(
                            IPTTS_valid_dataset.encodings["attention_mask"][
                                batch_index
                                * (args.batch_size) : (batch_index + 1)
                                * (args.batch_size)
                            ]
                        ).to(device),
                    )["logits"]

                    y_pred_after_bias_reduction = torch.cat(
                        (y_pred_after_bias_reduction, results_original_gender), 0
                    )

            DP = (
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

            if DP > best_DP:
                best_DP = DP
                torch.save(
                    model_modified.state_dict(),
                    model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                )

        model_modified.load_state_dict(
            torch.load(
                model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                map_location=device,
            )
        )

    elif args.intraprocessing_method == "adversarial_finetuning":
        critic_model = Critic(input_dimension=args.batch_size_adversarial).to(device)
        optimizer_critic_model = Adam(
            critic_model.parameters(), lr=args.learning_rate_critic_model
        )
        criterion_critic_model = torch.nn.MSELoss()

        optimizer_predictive_model = Adam(
            model_modified.parameters(), lr=args.learning_rate_predictive_model
        )
        criterion_predictive_model = CrossEntropyLoss()
        best_loss_predictive_model = torch.tensor(math.inf).to(torch.float32).to(device)

        for i in range(args.adversarial_finetuning_trials):
            model_modified.eval()
            critic_model.train()
            loss_critic_model = torch.tensor(0).to(torch.float32).to(device)
            for batch_index in range(
                int(np.ceil(len(IPTTS_valid_dataset) / args.batch_size_adversarial))
            ):
                with torch.no_grad():
                    results_original_gender = model_modified.forward(
                        input_ids=torch.tensor(
                            IPTTS_valid_dataset.encodings["input_ids"][
                                batch_index
                                * args.batch_size_adversarial : (batch_index + 1)
                                * args.batch_size_adversarial
                            ]
                        ).to(device),
                        attention_mask=torch.tensor(
                            IPTTS_valid_dataset.encodings["attention_mask"][
                                batch_index
                                * args.batch_size_adversarial : (batch_index + 1)
                                * args.batch_size_adversarial
                            ]
                        ).to(device),
                    )["logits"]

                inputs = (
                    torch.argmax(results_original_gender, axis=1)
                    .reshape(1, -1)
                    .float()
                    .to(device)
                )

                if (
                    batch_index
                    == int(
                        np.ceil(len(IPTTS_valid_dataset) / args.batch_size_adversarial)
                    )
                    - 1
                ):
                    # We add the padding if the the batch is the last one, to make sure they all have the same dimensions
                    padding = (
                        torch.zeros([1, args.batch_size_adversarial - inputs.shape[1]])
                        .float()
                        .to(device)
                    )
                    inputs = torch.cat((inputs, padding), 1)

                DP = 1 - torch.abs(
                    torch.mean(
                        inputs[
                            0, [x for x in idxs_male if x < args.batch_size_adversarial]
                        ]
                    )
                    - torch.mean(
                        inputs[
                            0,
                            [x for x in idxs_female if x < args.batch_size_adversarial],
                        ]
                    )
                )
                prediction = critic_model(inputs)
                loss = criterion_critic_model(prediction, DP)
                optimizer_critic_model.zero_grad()
                loss.backward()
                optimizer_critic_model.step()
                loss_critic_model += loss

            loss_critic_model /= (
                len(IPTTS_valid_dataset) / args.batch_size_adversarial
            )  # to get the average error per batch, we divide by the number of batches
            model_modified.train()
            critic_model.eval()
            print("overall critic loss", loss_critic_model)
            loss_predictive_model = torch.tensor(0).to(torch.float32).to(device)
            for batch_index in range(
                int(np.ceil(len(IPTTS_valid_dataset) / args.batch_size_adversarial))
            ):
                results_original_gender = model_modified.forward(
                    input_ids=torch.tensor(
                        IPTTS_valid_dataset.encodings["input_ids"][
                            batch_index
                            * args.batch_size_adversarial : (batch_index + 1)
                            * args.batch_size_adversarial
                        ]
                    ).to(device),
                    attention_mask=torch.tensor(
                        IPTTS_valid_dataset.encodings["attention_mask"][
                            batch_index
                            * args.batch_size_adversarial : (batch_index + 1)
                            * args.batch_size_adversarial
                        ]
                    ).to(device),
                )["logits"]

                inputs = (
                    torch.argmax(results_original_gender, axis=1)
                    .reshape(1, -1)
                    .float()
                    .to(device)
                )

                if (
                    batch_index
                    == int(
                        np.ceil(len(IPTTS_valid_dataset) / args.batch_size_adversarial)
                    )
                    - 1
                ):
                    # We add the padding if the the batch is the last one, to make sure they all have the same dimensions
                    padding = (
                        torch.zeros([1, args.batch_size_adversarial - inputs.shape[1]])
                        .float()
                        .to(device)
                    )
                    inputs = torch.cat((inputs, padding), 1)

                fairness = critic_model(inputs)

                loss = 1 - fairness
                optimizer_predictive_model.zero_grad()
                loss.backward()
                optimizer_predictive_model.step()
                loss_predictive_model += loss.item()

            loss_predictive_model /= (
                len(IPTTS_valid_dataset) / args.batch_size_adversarial
            )  # to get the average error per batch, we divide by the number of batches
            print("overall predictive loss", loss_predictive_model)
            if (
                loss_predictive_model < best_loss_predictive_model
                and loss_critic_model < args.epsilon_critic_model_loss
            ):
                # The best predictive model is the one that has the highest demographic parity, where the demographic parity os approximated by the critic model, but there is a condition which is that the approaximzation should be not more the 0.01 off the actual demographic parity.
                best_loss_predictive_model = loss_predictive_model
                torch.save(
                    model_modified.state_dict(),
                    model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                )

        model_modified.load_state_dict(
            torch.load(
                model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                map_location=device,
            )
        )

    elif args.intraprocessing_method == "layerwise_optimization":
        best_loss = torch.tensor(math.inf).to(torch.float32).to(device)
        total_params = len(list(model_modified.parameters()))
        for index, param in enumerate(model_modified.parameters()):
            if index < total_params - args.gbrt_last_k_weights:
                continue
            param_copy = copy.deepcopy(param)

            def objective(new_param):
                param.data[indices] = torch.tensor(new_param).to(device)
                model_modified.eval()
                with torch.no_grad():
                    y_pred_after_bias_reduction = torch.ones(
                        [
                            0,
                            len(set(train_dataset.labels)),
                        ]
                    ).to(device)
                    model_modified.eval()
                    for batch_index in range(
                        int(np.ceil(len(IPTTS_valid_dataset) / (args.batch_size)))
                    ):
                        with torch.no_grad():
                            results_original_gender = model_modified.forward(
                                input_ids=torch.tensor(
                                    IPTTS_valid_dataset.encodings["input_ids"][
                                        batch_index
                                        * (args.batch_size) : (batch_index + 1)
                                        * (args.batch_size)
                                    ]
                                ).to(device),
                                attention_mask=torch.tensor(
                                    IPTTS_valid_dataset.encodings["attention_mask"][
                                        batch_index
                                        * (args.batch_size) : (batch_index + 1)
                                        * (args.batch_size)
                                    ]
                                ).to(device),
                            )["logits"]

                            y_pred_after_bias_reduction = torch.cat(
                                (y_pred_after_bias_reduction, results_original_gender),
                                0,
                            )

                    DP = (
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

                    loss = 1 - DP

                return float(loss)

            mean = param.flatten().cpu().detach().numpy().mean()
            std = param.flatten().cpu().detach().numpy().std()
            num_elems = param.size().numel()
            ratio = min(
                1.0, 10000 / num_elems
            )  # This number is taken based on https://proceedings.neurips.cc/paper/2020/file/1d8d70dddf147d2d92a634817f01b239-Paper.pdf
            indices = torch.rand(param.size()) < ratio
            space = [
                Real(
                    float(x.cpu().detach()) - 2.2 * std,
                    float(x.cpu().detach()) + 2.2 * std,
                )
                for x in param[indices]
            ]

            res_gbrt = gbrt_minimize(
                objective, space, n_calls=args.gbrt_calls, verbose=True
            )

            if res_gbrt.fun < best_loss:
                param.data[indices] = torch.tensor(res_gbrt.x).to(device)
                torch.save(
                    model_modified.state_dict(),
                    model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                )
                best_loss = objective(res_gbrt.x)
            param.data = param_copy.data

        model_modified.load_state_dict(
            torch.load(
                model_dir + args.classifier_model + "_" + args.dataset + "_best.pt",
                map_location=device,
            )
        )

    if args.intraprocessing_method != "temperature_scaling":
        # because in the temperature scaling we already do this assessement for all values of beta, so no need to re-do it
        assess_performance_and_bias(
            model_original,
            model_modified,
            args.dataset,
            args.max_length,
            args.classifier_model,
            output_dir,
            (args.batch_size),
        )
