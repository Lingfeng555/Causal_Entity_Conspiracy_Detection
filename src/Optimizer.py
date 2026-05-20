import optuna
from optuna.study import Study
from optuna.trial import Trial
import torch
import torch.nn as nn
from optuna.samplers import CmaEsSampler
import os
import pandas as pd

from .dataset import TextDataset
from .Training_pipeline import TrainingPipeline
from .cefg.cefg import CEFG
from .models.Embedder import BertEmbedder

class Optimizer:

    study_name: str
    seed: int
    epochs: int
    learning_rate: float

    study: Study
    train_dataset: TextDataset
    test_dataset: TextDataset
    val_dataset: TextDataset
    embedder: BertEmbedder

    def __init__(self, 
                 train_dataset: TextDataset, 
                 test_dataset: TextDataset, 
                 val_dataset: TextDataset, 
                 embedder: BertEmbedder,
                 study_name: str,
                 seed: int,
                 epochs: int,
                 learning_rate: float,
                 ):
        """
        Initialize the Optimizer with a study name and storage URL.
        """

        self.train_dataset = train_dataset
        self.test_dataset = test_dataset
        self.val_dataset = val_dataset
        self.embedder = embedder
        self.seed = seed
        self.epochs = epochs
        self.learning_rate = learning_rate

        sampler = CmaEsSampler(
            sigma0=0.5,
            seed=seed,
            n_startup_trials=5,
            warn_independent_sampling=False
        )

        self.study_name = study_name
        self.study = optuna.create_study(
            sampler=sampler,
            study_name=self.study_name,
            direction="maximize",
        )

    def remove_all_pt_files(self, dir_path: str):
        """
        Elimina todos los archivos que terminen en .pt dentro de una carpeta
        y todas sus subcarpetas.

        Parámetros:
            ruta_carpeta (str): Ruta de la carpeta base.
        """
        for root, _, files in os.walk(dir_path):
            for file in files:
                if file.endswith(".pt"):
                    ruta_completa = os.path.join(root, file)
                    try:
                        os.remove(ruta_completa)
                    except Exception as e:
                        print("Error al eliminar", ruta_completa, ":", e)
                    
    def dividents(self,n: int) -> list[int]:
        """Devuelve una lista con todos los divisores positivos de n."""
        return [d for d in range(1, n + 1) if n % d == 0]

    def build_model_from_trial(self, trial: optuna.Trial, embedder: BertEmbedder) -> CEFG:
        # --- Basic spans / dropout ---
        max_span_width = trial.suggest_int("max_span_width", 4, 10)
        dropout_rate   = trial.suggest_float("dropout_rate", 0.0, 0.15)

        # --- Hypergraph / span config ---
        num_hyperlink  = trial.suggest_int("num_hyperlink", 4, 10)
        num_span_type  = trial.suggest_int("num_span_type", 4, 10)

        # --- Dimensions ---
        entity_dim = trial.suggest_int("entity_dim", 4, 32)
        entity_dim = entity_dim * 2
        possible_n_heads = [d for d in self.dividents(entity_dim) if d <= 16]

        hyperlink_features_dim = trial.suggest_int("hyperlink_features_dim", 4, 64)

        # --- Enricher (Transformer-like) ---
        enricher_n_heads = trial.suggest_int("enricher_n_heads", 0, len(possible_n_heads)-1)
        enricher_n_heads = possible_n_heads[enricher_n_heads]

        enricher_num_layers = trial.suggest_int("enricher_num_layers", 1, 8)
        # factor in [1, 8] * entity_dim
        enricher_dim_ff_factor = trial.suggest_int("enricher_dim_feedforward_factor", 1, 8)
        enricher_dim_feedforward = enricher_dim_ff_factor * entity_dim

        enricher_use_cls = True  # constant
        enricher_max_len = 200 # constant
        enricher_padding_value = 0.0  # constant

        # --- Hyperlink classifier MLP hidden dims (monotonically decreasing) ---
        # number of hidden layers
        hyper_link_classifier_hidden_dim = [] # Constant

        # --- Activation choice for hyperlink classifier ---
        act_name = trial.suggest_categorical(
            "hyper_link_classifier_activation",
            ["ReLU", "GELU", "SiLU", "LeakyReLU", "ELU"]
        )
        if act_name == "ReLU":
            hyper_link_classifier_activation = nn.ReLU()
        elif act_name == "GELU":
            hyper_link_classifier_activation = nn.GELU()
        elif act_name == "SiLU":
            hyper_link_classifier_activation = nn.SiLU()
        elif act_name == "LeakyReLU":
            hyper_link_classifier_activation = nn.LeakyReLU()
        elif act_name == "ELU":
            hyper_link_classifier_activation = nn.ELU()
        else:
            raise ValueError(f"Unknown activation {act_name}")

        # --- Gumbel sigmoid (constants) ---
        gumbel_sigmoid_tau  = 0.5
        gumbel_sigmoid_hard = True

        # --- Hypergraph network ---
        hyper_graph_hidden_dim = trial.suggest_int("hyper_graph_hidden_dim", 16, 128)
        hyper_graph_out_dim    = trial.suggest_int("hyper_graph_out_dim", 16, 128)
        
        possible_hyper_graph_heads = [d for d in self.dividents(hyper_graph_hidden_dim) if d <= 16]

        hyper_graph_dropout    = trial.suggest_float("hyper_graph_dropout", 0.0, 0.12)
        hgt_num_layers         = trial.suggest_int("hgt_num_layers", 2, 8)
        hyper_graph_heads     = trial.suggest_int("hyper_graph_heads", 0, len(possible_hyper_graph_heads)-1)
        hyper_graph_heads     = possible_hyper_graph_heads[hyper_graph_heads]
        num_outputs = 1  # BCEWithLogitsLoss

        hyper_graph_feature_extractor = "HyperHGT" # constant

        # ---- Build the model ----
        model = CEFG(
            embedder=embedder,
            max_span_width=max_span_width,
            dropout_rate=dropout_rate,
            num_hyperlink=num_hyperlink,
            num_span_type=num_span_type,
            entity_dim=entity_dim,
            hyperlink_features_dim=hyperlink_features_dim,
            enricher_n_heads=enricher_n_heads,
            enricher_num_layers=enricher_num_layers,
            enricher_dim_feedforward=enricher_dim_feedforward,
            enricher_use_cls=enricher_use_cls,
            enricher_max_len=enricher_max_len,
            enricher_padding_value=enricher_padding_value,
            hyper_link_classifier_hidden_dim=hyper_link_classifier_hidden_dim,
            hyper_link_classifier_activation=hyper_link_classifier_activation,
            gumbel_sigmoid_tau=gumbel_sigmoid_tau,
            gumbel_sigmoid_hard=gumbel_sigmoid_hard,
            hyper_graph_hidden_dim=hyper_graph_hidden_dim,
            hyper_graph_out_dim=hyper_graph_out_dim,
            hyper_graph_heads=hyper_graph_heads,
            hyper_graph_dropout=hyper_graph_dropout,
            hgt_num_layers=hgt_num_layers,
            num_outputs=num_outputs,
            hyper_graph_feature_extractor=hyper_graph_feature_extractor,
        )

        return model

    def objective(self, trial: Trial) -> float:
        """
        Objective function for hyperparameter optimization.
        """

        # Build model from trial
        model = self.build_model_from_trial(trial, embedder=self.embedder)

        # Initialize and train the model using the TrainingPipeline
        pipeline = TrainingPipeline(
            train_dataset=self.train_dataset,
            test_dataset=self.test_dataset,
            val_dataset=self.val_dataset,
            model=model,
            learning_rate=self.learning_rate,
            name=self.study_name + "_trial_" + str(trial.number),
            show_logs=False,
        )
        try: 
            best_f1 = pipeline.train(epochs=self.epochs)
            self.remove_all_pt_files(os.path.join("checkpoints", self.study_name + "_trial_" + str(trial.number)))
        except:
            best_f1 = 0.0
        torch.cuda.empty_cache()
        del pipeline
        return best_f1
    
    def optimize(self, n_trials: int):
        """
        Run the optimization process for a specified number of trials.
        """
        save_dir = os.path.join("study", self.study_name)
        os.makedirs(save_dir, exist_ok=True)
        self.study.optimize(self.objective, n_trials=n_trials)
        df = self.study.trials_dataframe()
        df.to_csv(os.path.join(save_dir, f"{self.study_name}_trials.csv"), index=False)
