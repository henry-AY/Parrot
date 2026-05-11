import argparse
import os
from train import train_parrot
from generate import generate_samples

def main():
    parser = argparse.ArgumentParser(prog='Parrot', description='Phil: Parrot VAE Data Engine')
    subparsers = parser.add_subparsers(dest='command')

    # 1. The "Do Everything" Command (For your research paper workflow)
    run_all_parser = subparsers.add_parser('batch', help="Train the model, generate data, and output all charts.")
    run_all_parser.add_argument('--data', type=str, default='data/B0005_discharge.csv')
    run_all_parser.add_argument('--epochs', type=int, default=20)
    run_all_parser.add_argument('--beta', type=float, default=1.0)
    run_all_parser.add_argument('--lim', type=int, default=1) # TODO must be positve

    # 2. Individual Commands (For maintenance/testing)
    train_parser = subparsers.add_parser('train', help="Only train the model.")
    train_parser.add_argument('--data', type=str, required=True)
    
    gen_parser = subparsers.add_parser('generate', help="Only generate data from existing weights.")
    gen_parser.add_argument('--samples', type=int, default=330)

    args = parser.parse_args()

    # Ensure output directories exist
    os.makedirs("weights", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    if args.command == 'batch':
        print(f"🔄 Starting end-to-end Parrot Pipeline...")
        
        betas_to_test = [args.beta + i for i in range(args.lim)]

        for current_beta in betas_to_test:
            print(f"\n --- Beta = {current_beta} ---")

            dataset_bounds = train_parrot(csv_path=args.data, epochs=args.epochs, beta=current_beta)

            generate_samples(
                csv_path=args.data, 
                v_min=dataset_bounds['min'], 
                v_max=dataset_bounds['max'], 
                beta=current_beta
            )

        print("\n✅ Pipeline Complete! Check your root directory for the PNG charts.")

    elif args.command == 'train':
        train_parrot(csv_path=args.data)
    elif args.command == 'generate':
        # Fallback values if running generation blindly
        generate_samples(csv_path="data/B0005_discharge.csv", v_min=2.48, v_max=4.19)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()