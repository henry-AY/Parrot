import argparse
import os
import json
import optuna
from train import train_parrot
from generate import generate_samples
from tqdm import tqdm

def load_config(config_path="config.json"):
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}

def main():
    config = load_config()
    
    parser = argparse.ArgumentParser(prog='Parrot', description='Parrot VAE Data Engine')
    subparsers = parser.add_subparsers(dest='command', required=True)

    # Shared Arguments
    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument('--data', type=str, default=config.get('data_path'))
    parent_parser.add_argument('--seq-len', type=int, default=config.get('seq_len'))
    parent_parser.add_argument('--latent-dim', type=int, default=config.get('latent_dim'))

    # End-to-End & Train Arguments
    train_parent = argparse.ArgumentParser(add_help=False, parents=[parent_parser])
    train_parent.add_argument('--epochs', type=int, default=config.get('epochs'))
    train_parent.add_argument('--batch-size', type=int, default=config.get('batch_size'))
    train_parent.add_argument('--lr', type=float, default=config.get('lr'))
    train_parent.add_argument('--beta-warmup', type=int, default=config.get('beta_warmup'))

    # Commands
    run_all = subparsers.add_parser('end-to-end', parents=[train_parent])
    run_all.add_argument('--beta', type=float, default=config.get('beta'))
    run_all.add_argument('--lim', type=int, default=1)
    run_all.add_argument('--temp', type=float, default=config.get('temperature'))

    study = subparsers.add_parser('study', parents=[train_parent])
    study.add_argument('--trials', type=int, default=20)

    train = subparsers.add_parser('train', parents=[train_parent])
    train.add_argument('--beta', type=float, default=config.get('beta'))

    gen = subparsers.add_parser('generate', parents=[parent_parser])
    gen.add_argument('--beta', type=float, default=config.get('beta'))
    gen.add_argument('--temp', type=float, default=config.get('temperature'))
    gen.add_argument('--samples', type=int, default=330)

    args = parser.parse_args()

    os.makedirs("weights", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("img", exist_ok=True)

    if args.command == 'end-to-end':
        betas = [args.beta + i for i in range(max(1, args.lim))]
        for current_beta in tqdm(betas, desc="Batch Progress", unit="exp", leave=False):
            res = train_parrot(
                csv_path=args.data, epochs=args.epochs, beta=current_beta,
                batch_size=args.batch_size, seq_len=args.seq_len, 
                latent_dim=args.latent_dim, lr=args.lr, beta_warmup=args.beta_warmup
            )
            generate_samples(
                csv_path=args.data, v_min=res['min'], v_max=res['max'], 
                history=res['history'], beta=current_beta, seq_len=args.seq_len, 
                latent_dim=args.latent_dim, temp=args.temp
            )

    elif args.command == 'study':
        def objective(trial):
            trial_lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)
            trial_beta = trial.suggest_float('beta', 1.0, 10.0)
            trial_latent = trial.suggest_int('latent_dim', 3, 10)
            
            res = train_parrot(
                csv_path=args.data, epochs=args.epochs, beta=trial_beta,
                batch_size=args.batch_size, seq_len=args.seq_len, 
                latent_dim=trial_latent, lr=trial_lr, beta_warmup=args.beta_warmup,
                show_pbar=False
            )
            return res['history']['mmd'][-1]

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=args.trials)
        
        print("\n=== OPTIMIZATION COMPLETE ===")
        print(f"Best MMD Score: {study.best_value:.6f}")
        print(f"Optimal Parameters: {study.best_params}")
        
        with open("weights/best_params.json", "w") as f:
            json.dump(study.best_params, f, indent=4)

    elif args.command == 'train':
        train_parrot(
            csv_path=args.data, epochs=args.epochs, beta=args.beta,
            batch_size=args.batch_size, seq_len=args.seq_len, 
            latent_dim=args.latent_dim, lr=args.lr, beta_warmup=args.beta_warmup
        )

    elif args.command == 'generate':
        generate_samples(
            csv_path=args.data, v_min=2.0, v_max=4.2, history={"mse": [0], "mmd": [0]},
            beta=args.beta, seq_len=args.seq_len, latent_dim=args.latent_dim, temp=args.temp
        )

if __name__ == "__main__":
    main()