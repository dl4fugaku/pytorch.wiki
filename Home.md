Script to build/install pytorch (and all it dependencies) on TX2:<br/><br/>

```
#!/bin/sh<br/> 
####Prepare spack####<br/>
git clone https://github.com/spack/spack.git<br/>
cd spack<br/>
. share/spack/setup-env.sh<br/> 
spack find<br/>

####Compilers####<br/>
PY=python@3.5.6<br/>
GCC=gcc@5.4.0<br/>

####Spack prepare env####<br/>
spack install $GCC % gcc@4.8.5<br/>
spack load $GCC<br/>
spack install cmake % $GCC<br/>
spack install openblas % $GCC<br/>
spack install --yes-to-all $PY % $GCC<br/>
spack load $PY<br/>
spack install py-numpy  ^ $PY % $GCC<br/>
spack install py-pyyaml  ^ $PY % $GCC<br/>
spack install py-pip ^ $PY % $GCC<br/>
a0=$(spack find | grep @ | cat -n | grep '/| $GCC |' | awk '{print $1}')<br/>
lines=$(spack find | grep @ | cat | grep -c .)<br/>
ff=$(spack find | tail -n $((lines-a0)))<br/>
echo $ff<br/>
for i in $ff; do<br/>
     cmd="spack load $i % $GCC"<br/>
     echo $cmd<br/>
     eval $cmd<br/>
done<br/>

####compile & install pytorch####<br/>
cd ..<br/>
git clone --recursive https://github.com/pytorch/pytorch<br/>
cd pytorch<br/>
export USE_CUDNN=0<br/>
export USE_FBGEMM=0<br/>
export BUILD_TEST=0<br/>
export USE_NNPACK=0<br/>
export USE_QNNPACK=0<br/>
export USE_DISTRIBUTED=0<br/>
export USE_SYSTEM_NCCL=0<br/>
export BUILD_CAFFE2_OPS=0<br/>
export MAX_JOBS=16<br/>
#python setup.py install --user<br/>
a0=$(spack find | grep @ | cat -n | grep '/| $GCC |' | awk '{print $1}')<br/>
lines=$(spack find | grep @ | cat | grep -c .)<br/>
ff=$(spack find | tail -n $((lines-a0)))<br/>
echo $ff<br/>
for i in $ff; do<br/>
       cmd="spack load $i % $GCC"<br/>
       echo $cmd<br/>
       eval $cmd<br/>
done<br/>
pip install torchvision<br/>
```