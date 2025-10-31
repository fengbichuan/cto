import sys
sys.path.append("../")
from trainer import netTrainer
from options import NetworkIOptions

def main():
    opt = NetworkIOptions(isTrain=True)
    opt.parse()
    opt.save_options()

    print("main Start Training!!!!")
    trainer = netTrainer(opt)
    trainer.set_GPU_device()
    trainer.set_logging()
    trainer.set_randomseed()
    trainer.set_network()
    trainer.set_optimizer()
    trainer.set_dataloader()
    trainer.run()

if __name__ == "__main__":
    main()