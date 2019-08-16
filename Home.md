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