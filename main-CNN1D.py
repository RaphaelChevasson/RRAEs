""" Example script to train an RRAE with CNN encoder/decoder on curves (1D). """
import RRAEs.config # Include this in all your scripts
from RRAEs.AE_classes import *
from RRAEs.training_classes import RRAE_Trainor_class
from RRAEs.trackers import RRAE_gen_Tracker, RRAE_fixed_Tracker, RRAE_pars_Tracker
import jax.random as jrandom
from RRAEs.utilities import get_data

import pandas as pd
import numpy as np
import pdb
import matplotlib.pyplot as plt
from datetime import datetime

if __name__ == "__main__":
    # Step 1: Get the data - replace this with your own data of the same shape.
    problem = "shift"

    input_q = pd.read_csv("./snapshots_tot/S_q.csv")
    input_eps = pd.read_csv("./snapshots_tot/S_eps_v.csv")

    # Normalisation des courbes
    q_min, q_max, eps_min, eps_max = np.min(input_q), np.max(input_q), np.min(input_eps), np.max(input_eps)
    input_q = (input_q - q_min) / (q_max - q_min)
    input_eps = (input_eps - eps_min) / (eps_max - eps_min)
    
    x = np.stack([input_q.T, input_eps.T])
    x_min = np.array([q_min, eps_min]).reshape(-1, 1, 1)
    x_max = np.array([q_max, eps_max]).reshape(-1, 1, 1)
    x_train = x[:,:,5:]
    x_test = x[:,:,:5]
    
    # C is channels, D0 is width, D1 is height, and Ntr is the number of training samples.
    print(f"Shape of data is {x_train.shape} (C x T x Ntr).")

    # Step 2: Specify the model to use, Strong_RRAE_CNN is ours (recommended).
    method = "RRAE"

    model_cls =  RRAE_CNN1D

    loss_type = "RRAE"  # Specify the loss type, according to the model chosen.

    # Step 3: Specify the archietectures' parameters:
    latent_size = 200  # latent space dimension
    k_max = 10  # number of features in the latent space (after the truncated SVD).
    
    # Step 4: Define your trainor, with the model, data, and parameters.
    # Use RRAE_Trainor_class for the Strong RRAEs, and Trainor_class for other architetures.
    trainor = RRAE_Trainor_class(
        x_train,
        model_cls,
        latent_size=latent_size,
        channels=x_train.shape[0],
        input_dim=x_train.shape[1],
        k_max=k_max,
        folder=f"{problem}",
        file=f"{method}_{problem}_test.pkl",
        norm_in="None",
        norm_out="None",
        out_train=x_train,
        kwargs_enc={
            "width_CNNs": [32, 64, 128],
            "kernel_conv": 3,
            "stride": 2,
            "padding": 1,
        },
        kwargs_dec={
            "width_CNNs": [32, 8],
            "kernel_conv": 3,
            "stride": 2,
            "padding": 1,
            # "final_activation": lambda x: jnn.sigmoid(x), # x of shape (C, D, D)
        },
        key=jrandom.PRNGKey(500),
    )

    # Step 5: Define the kw arguments for training. When using the Strong RRAE formulation,
    # you need to specify training kw arguments (first stage of training with SVD to
    # find the basis), and fine-tuning kw arguments (second stage of training with the
    # basis found in the first stage).
    training_kwargs = {
        "step_st": [20_000],  # Increase those to train well
        "batch_size_st": [32],
        "lr_st": [1e-3],
        "print_every": 1,
        # "save_every": 789,
        "loss_type": loss_type,
        "tracker": RRAE_gen_Tracker(k_init=k_max, patience_init=3000, patience_not_right=1000, perf_loss=1),
    }

    ft_kwargs = {
        "step_st": [0], # Increase if you want to fine tune
        "batch_size_st": [64],
        "lr_st": [1e-4, 1e-6, 1e-7, 1e-8],
        "print_every": 100,
        # "save_every": 50,
    }

    # Step 6: Train the model and get the predictions.
    trainor.fit(
        x_train,
        x_train,
        training_key=jrandom.key(50),
        training_kwargs=training_kwargs,
        ft_kwargs=ft_kwargs,
        # pre_func_inp=pre_func_inp,
        # pre_func_out=pre_func_out,
    )
    preds = trainor.evaluate(
        x_train, x_train, x_test, x_test, #None, pre_func_inp, pre_func_out
    )
    # NOTE: preds are not saved so uncomment last line if you want to save/plot etc.

    trainor.save_model()


    # Plots:

    def denorm(x):
        return x * (x_max - x_min) + x_min

    xp_name = 'adaptative'

    # Train set
    plt.figure()
    plt.subplot(1, 2, 1)
    plt.plot(denorm(x_train)[0], c='b')
    plt.plot(denorm(preds['y_pred_train_o'])[0], c='r', linestyle='-')
    plt.subplot(1, 2, 2)
    plt.plot(denorm(x_train)[1], c='b')
    plt.plot(denorm(preds['y_pred_train_o'])[1], c='r', linestyle='-')
    plt.savefig(f"./plots/{xp_name}_{datetime.now()}_train_curves.svg")
    plt.show()

    # Test set
    plt.figure()
    plt.subplot(1, 2, 1)
    plt.plot(denorm(x_test)[0], c='b')
    plt.plot(denorm(preds['y_pred_test_o'])[0], c='r', linestyle='-')
    plt.subplot(1, 2, 2)
    plt.plot(denorm(x_test)[1], c='b')
    plt.plot(denorm(preds['y_pred_test_o'])[1], c='r', linestyle='-')
    plt.savefig(f"./plots/{xp_name}_{datetime.now()}_test_curves.svg")
    plt.show()

    # SVD modes energies
    lat = trainor.model.latent(x_train, apply_basis=trainor.basis)
    u, s, v = np.linalg.svd(lat)
    plt.figure()
    plt.scatter(np.arange(s.shape[0]), s)
    plt.savefig(f"./plots/{xp_name}_{datetime.now()}_singular_values.svg")
    plt.show()

    # Uncomment the following line if you want to hold the session to check your
    # results in the console.
    pdb.set_trace()
