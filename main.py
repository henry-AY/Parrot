import argparse
import os
from train import train_parrot
from generate import generate_samples
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(prog='Parrot', description='Parrot VAE Data Engine')
    subparsers = parser.add_subparsers(dest='command')

    # 'batch' runs the entire pipeline
    run_all_parser = subparsers.add_parser('end-to-end', help="Train the model, generate data, and output all charts.")
    run_all_parser.add_argument('--data', type=str, default='data/B0005_discharge.csv')
    run_all_parser.add_argument('--epochs', type=int, default=20)
    run_all_parser.add_argument('--beta', type=float, default=1.0)
    run_all_parser.add_argument('--lim', type=int, default=1) # TODO must be positve

    # individual commands (for maintenance/testing)
    train_parser = subparsers.add_parser('train', help="Only train the model.")
    train_parser.add_argument('--data', type=str, required=True)
    
    gen_parser = subparsers.add_parser('generate', help="Only generate data from existing weights.")
    gen_parser.add_argument('--samples', type=int, default=330)

    args = parser.parse_args()

    # Ensure output directories exist
    os.makedirs("weights", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if args.command == 'end-to-end':
        print(f"Starting...")
        
        betas_to_test = [args.beta + i for i in range(args.lim)]

        for current_beta in tqdm(betas_to_test, desc="Overall batch Progress", unit="experiment", leave=False):
            results = train_parrot(csv_path=args.data, epochs=args.epochs, beta=current_beta)
        
            generate_samples(
                csv_path=args.data, 
                v_min=results['min'], 
                v_max=results['max'], 
                history=results['history'],
                beta=current_beta
            )

        print("\nFinished. Check your root directory for the PNG charts.") # TODO potentially add directories where everything is saved. 

    elif args.command == 'train':
        train_parrot(csv_path=args.data) # TODO add additional params if necessary
    elif args.command == 'generate':
        # TODO fill out standard generate_samples
        # Fallback values if running generation blindly
        generate_samples(csv_path="data/B0005_discharge.csv", v_min=2.48, v_max=4.19)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()