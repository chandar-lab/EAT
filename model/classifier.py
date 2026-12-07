import torch
import numpy as np
import wandb
from transformers import BertForSequenceClassification, RobertaForSequenceClassification
from model.data_loader import data_loader
from pathlib import Path
from torch.optim import Adam
from model.cross_entropy_weighted import CrossEntropyLoss


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
softmax = torch.nn.Softmax(dim= -1).to(device)


def training_epoch(
    apply_instance_weighting,
    apply_gender_blindness,
    apply_entropy_maximization,
    alpha_entropy_maximization,
    batch_size,
    epoch,
    optimizer,
    device,
    model,
    train_dataset,
    dataset_name,
    use_wandb,
):
    """
    Compute the loss on the training data. 
    args:
        batch_size: the batch size
        epoch: the current epoch number
        optimizer: the optimizer used to minimize the loss
        device: the current device (cpu or gpu)
        model: the classifier used
        train_dataset: the training data object
        use_wandb: whether or not to use wandb
    returns:
        loss (torch.tensor): the training epoch loss
    """
    logs = dict()
    model.train()
    compute_gradient = True
    epoch_accuracy, loss = epoch_loss(
        apply_instance_weighting,
        apply_gender_blindness,
        apply_entropy_maximization,
        alpha_entropy_maximization,
        batch_size,
        optimizer,
        device,
        model,
        train_dataset,
        dataset_name,
        compute_gradient,
    )
    
    logs["training_accuracy"] = epoch_accuracy.cpu().numpy()
    logs["epoch"] = epoch + 1
    if(use_wandb):
        wandb.log(logs)    
    
    return loss


def validation_epoch(
    apply_instance_weighting,
    apply_gender_blindness,
    apply_entropy_maximization,
    alpha_entropy_maximization,
    batch_size,
    epoch,
    optimizer,
    device,
    model,
    val_dataset,
    best_validation_loss,
    model_dir,
    dataset_name,
    classifier_model,
    use_wandb,
):
    """
    Compute the loss on the validation data. 
    args:
        batch_size: the batch size
        epoch: the current epoch number
        optimizer: the optimizer used to minimize the loss
        device: the current device (cpu or gpu)
        model: the classifier used
        val_dataset: the validation data object
        best_validation_loss: the lowest validation loss over the previous epochs
        model_dir: the directory in which wwe save the best model
        dataset: the dataset name
        classifier_model: the model name
        use_wandb: whether or not to use wandb
    returns:
        loss (torch.tensor): the validation epoch loss
    """
    logs = dict()
    model.eval()
    compute_gradient = False
    
    with torch.no_grad():
        epoch_accuracy, loss = epoch_loss(
            apply_instance_weighting,
            apply_gender_blindness,
            apply_entropy_maximization,
            alpha_entropy_maximization,
            batch_size,
            optimizer,
            device,
            model,
            val_dataset,
            dataset_name,
            compute_gradient,
        )

        logs["validation_accuracy"] = epoch_accuracy.cpu().numpy()
        # We add 1 because python starts with 0 instead of 1
        logs["epoch"] = epoch + 1
        if use_wandb:
            wandb.log(logs)
            
        # For model selection, we simply choose the model with the lowest validation loss
        if loss < best_validation_loss:
            best_validation_loss = loss
            torch.save(
                model.state_dict(),
                model_dir
                + classifier_model
                + "_"
                + dataset_name
                + "_best.pt",        
            )

    return loss, best_validation_loss


def epoch_loss(
    apply_instance_weighting,
    apply_gender_blindness,
    apply_entropy_maximization,
    alpha_entropy_maximization,
    batch_size,
    optimizer,
    device,
    model,
    dataset,
    dataset_name,
    compute_gradient,
):
    """
    Compute the loss for 1 epoch.
    args:
        batch_size: the batch size
        optimizer: the optimizer used to minimize the loss
        device: the current device (cpu or gpu)
        model: the classifier used
        dataset: the dataset object
        compute_gradient: whether or not to compute the gradient
    returns:
        epoch_accuracy: the epoch average accuracy
        loss: the  epoch loss
    """
    epoch_accuracy = torch.tensor(0.0).to(device)
    criterion = CrossEntropyLoss()
    epoch_loss = torch.tensor(0).to(torch.float32).to(device)

    for i in range(int(np.ceil(len(dataset) / batch_size))):
           
        if apply_gender_blindness:
            results_original_gender = model(
                input_ids=torch.tensor(
                    dataset.encodings_gender_blind["input_ids"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
                attention_mask=torch.tensor(
                    dataset.encodings_gender_blind["attention_mask"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
            )

        else:
            results_original_gender = model(
                input_ids=torch.tensor(
                    dataset.encodings["input_ids"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
                attention_mask=torch.tensor(
                    dataset.encodings["attention_mask"][
                        i * batch_size : (i + 1) * batch_size
                    ]
                ).to(device),
            )

        batch_accuracy = []
        
        accuracy = (
            torch.argmax(results_original_gender["logits"], axis=1)
            == torch.tensor(
                dataset.labels[i * batch_size : (i + 1) * batch_size]
            ).to(device)
        ).double()

        batch_accuracy.append(accuracy)

        epoch_accuracy += torch.sum(torch.stack(batch_accuracy)) / batch_size

        output_dim = results_original_gender["logits"].shape[1]

        targets = torch.tensor(
            dataset.labels[i * batch_size : (i + 1) * batch_size]
        ).to(device)

        if apply_instance_weighting:
            instance_weights = torch.tensor(
                dataset.weights[
                    i * batch_size : (i + 1) * batch_size
                ]
            ).to(device)
            loss = (
                criterion(
                    results_original_gender["logits"].contiguous().view(-1, output_dim),
                    targets.contiguous().view(-1),
                    weights = instance_weights.contiguous().view(-1),
                )
            )
        else:
            loss = (
                criterion(
                    results_original_gender["logits"].contiguous().view(-1, output_dim),
                    targets.contiguous().view(-1),
                )
            )       

            if apply_entropy_maximization:
                self_attention_mask = torch.unsqueeze(torch.tensor(
                        dataset.encodings["attention_mask"][
                            i * batch_size : (i + 1) * batch_size
                        ]
                    ).to(device), -1) * torch.transpose(torch.unsqueeze(torch.tensor(
                        dataset.encodings["attention_mask"][
                            i * batch_size : (i + 1) * batch_size
                        ]
                        ).to(device), -1),1,2)

                for layer in range(len(results_original_gender["attentions"])):
                    self_attention_avg_head = torch.mean(results_original_gender["attentions"][layer], 1)[self_attention_mask!=0]
                    loss -= alpha_entropy_maximization * torch.mean(-torch.mul(self_attention_avg_head, torch.log(self_attention_avg_head)))

        if compute_gradient:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        epoch_loss += loss
    # To compute the average accuracy/loss per epoch, we need to divide by the number of batches, which is the number of examples divided by the batch size
    epoch_accuracy /= (len(dataset) / batch_size)
    epoch_loss /= (len(dataset) / batch_size)

    return epoch_accuracy, epoch_loss


def train_classifier(
    model,
    dataset_name,
    max_length,
    classifier_model,
    batch_size,
    model_dir,
    num_epochs,
    learning_rate,
    use_wandb,
    output_attentions,
    output_hidden_states,
    alpha_entropy_maximization,
    apply_instance_weighting = None,
    apply_gender_blindness = None,
    apply_entropy_maximization = None,
    apply_data_augmentation=None,
    apply_data_substitution=None,
    data_augmentation_ratio=None,
    data_substitution_ratio=None,  
):
    """
    args:
        batch_size: the batch size
        model: the classifier used
        model_dir: the directory in which wwe save the best model
        dataset: the dataset name
        classifier_model: the model name
        use_wandb: whether or not to use wandb
        max_length: The maximum length of the sentences that we classify (in terms of the number of tokens)
        num_epochs: the number of epochs to train the model
        learning_rate: the learning rate of the classifier
    returns:
        model: the model after training
    """
    # Load the dataset
    train_dataset, val_dataset, _ = data_loader(
        dataset_name,
        max_length,
        classifier_model,
        apply_data_augmentation=apply_data_augmentation,
        apply_data_substitution=apply_data_substitution,
        data_augmentation_ratio=data_augmentation_ratio,
        data_substitution_ratio=data_substitution_ratio,        
    )

    if classifier_model in [
        "bert-base-cased",
        "bert-large-cased",
        "distilbert-base-cased",
        "bert-base-uncased",
        "bert-large-uncased",
        "distilbert-base-uncased",
    ]:
        huggingface_model = BertForSequenceClassification
    elif classifier_model in ["roberta-base", "distilroberta-base"]:
        huggingface_model = RobertaForSequenceClassification

    # Define pretrained tokenizer and model
    model_name = classifier_model
    model = huggingface_model.from_pretrained(
        "./saved_models/cached_models/" + model_name,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        num_labels=len(set(train_dataset.labels)),
    )

    model = model.to(device)
    best_validation_loss = torch.tensor(float("inf")).to(device)
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    
    for epoch in range(num_epochs):
        print("epoch number", epoch)
        training_loss = training_epoch(
            apply_instance_weighting,
            apply_gender_blindness,
            apply_entropy_maximization,
            alpha_entropy_maximization,
            batch_size,
            epoch,
            optimizer,
            device,
            model,
            train_dataset,
            dataset_name,
            use_wandb,
        )
        validation_loss, best_validation_loss = validation_epoch(
            apply_instance_weighting,
            apply_gender_blindness,
            apply_entropy_maximization,
            alpha_entropy_maximization,
            batch_size,
            epoch,
            optimizer,
            device,
            model,
            val_dataset,
            best_validation_loss,
            model_dir,
            dataset_name,
            classifier_model,
            use_wandb,
        )
        print("training_loss", training_loss)
        print("validation_loss", validation_loss)
                                
    # Load the model that has the best performance on the validation data
    model.load_state_dict(
        torch.load(
            model_dir
            + classifier_model
            + "_"
            + dataset_name
            + "_best.pt",
            map_location=device,
        )
    )

    return model

    