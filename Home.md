Script to build/install pytorch (and all it dependencies) on TX2:<br/><br/>

```
#!/bin/sh
echo "####spack env cleaning####"
#rm -rf ~/.spack
#if you are not using spack for other work, pls uncomment the line above in this part to clean env for spack
​
echo "####Prepare spack####"
git clone https://github.com/spack/spack.git
cd spack
. share/spack/setup-env.sh 
spack find
spack compilers
​
​
echo "####Compilers####"
PY=python@3.5.6
GCC=gcc@5.4.0
echo $PY
echo $GCC
echo "GCC version now:"
gcc --version
echo "####Spack prepare env####"
spack install $GCC % gcc@4.8.5
. share/spack/setup-env.sh
echo "####load gcc####"
spack load $GCC
echo "####add compiler####"
spack compiler find
​
echo "####Complier installed####"
spack find
spack compilers
​
spack install cmake % $GCC
spack install openblas % $GCC
spack install --yes-to-all $PY % $GCC
spack load $PY
spack install py-numpy  ^ $PY % $GCC
spack install py-pyyaml  ^ $PY % $GCC
spack install py-pip ^ $PY % $GCC
​
spack find
​
a0=$(spack find | grep @ | cat -n | grep "/ $GCC" | awk '{print $1}')
lines=$(spack find | grep @ | cat | grep -c .)
ff=$(spack find | tail -n $((lines-a0)))
echo $ff
for i in $ff; do
       cmd="spack load $i % $GCC"
       echo $cmd
       eval $cmd
done
​
echo "####compile & install pytorch####"
cd ..
git clone --recursive https://github.com/pytorch/pytorch
cd pytorch
export USE_CUDNN=0
export USE_FBGEMM=0
export BUILD_TEST=0
export USE_NNPACK=0
export USE_QNNPACK=0
export USE_DISTRIBUTED=0
export USE_SYSTEM_NCCL=0
export BUILD_CAFFE2_OPS=0
export MAX_JOBS=16
python setup.py install --user
a0=$(spack find | grep @ | cat -n | grep "/ $GCC" | awk '{print $1}')
lines=$(spack find | grep @ | cat | grep -c .)
ff=$(spack find | tail -n $((lines-a0)))
echo $ff
for i in $ff; do
       cmd="spack load $i % $GCC"
       echo $cmd
       eval $cmd
done
pip install torchvision
```

Next, run this script from the installation directory to load libraries before using pytroch
```
#!/bin/sh
cd spack
. share/spack/setup-env.sh
GCC=gcc@5.4.0
a0=$(spack find | grep @ | cat -n | grep "/ $GCC" | awk '{print $1}')
lines=$(spack find | grep @ | cat | grep -c .)
ff=$(spack find | tail -n $((lines-a0)))
echo $ff
for i in $ff; do
       cmd="spack load $i % $GCC"
       echo $cmd
       eval $cmd
done
```

Pytorch script for training a model for MNIST

```
from __future__ import print_function
import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 20, 5, 1)
        self.conv2 = nn.Conv2d(20, 50, 5, 1)
        self.fc1 = nn.Linear(4*4*50, 500)
        self.fc2 = nn.Linear(500, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = x.view(-1, 4*4*50)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)
    
def train(args, model, device, train_loader, optimizer, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = F.nll_loss(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))

def test(args, model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction='sum').item() # sum up batch loss
            pred = output.argmax(dim=1, keepdim=True) # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=10, metavar='N',
                        help='number of epochs to train (default: 10)')
    parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                        help='learning rate (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.5, metavar='M',
                        help='SGD momentum (default: 0.5)')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=10, metavar='N',
                        help='how many batches to wait before logging training status')
    
    parser.add_argument('--save-model', action='store_true', default=False,
                        help='For Saving the current Model')
    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    torch.manual_seed(args.seed)

    device = torch.device("cuda" if use_cuda else "cpu")

    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST('../data', train=True, download=True,
                       transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize((0.1307,), (0.3081,))
                       ])),
        batch_size=args.batch_size, shuffle=True, **kwargs)
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST('../data', train=False, transform=transforms.Compose([
                           transforms.ToTensor(),
                           transforms.Normalize((0.1307,), (0.3081,))
                       ])),
        batch_size=args.test_batch_size, shuffle=True, **kwargs)


    model = Net().to(device)
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    start = time.time()	
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, epoch)
        test(args, model, device, test_loader)
    end = time.time()
    if (args.save_model):
        torch.save(model.state_dict(),"mnist_cnn.pt")
    print("\nTotal runtime is: ",end-start, " seconds")    
if __name__ == '__main__':
    main()
```