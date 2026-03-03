#-------------[ IMPORT(S) ]-------------#

from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader
from random import randint
import torch
# import time
import heapq

#-------------[ MODULE VARIABLE(S) ]-------------#

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,),(0.5,))
])

trainSet = CIFAR10(
    root="./data",
    download=True,
    transform=transform
)
testSet = CIFAR10(
    root="./data",
    download=True,
    train=False,
    transform=transform
)

trainLoader = DataLoader(trainSet, batch_size=4, shuffle=True)
testLoader = DataLoader(testSet, batch_size=4, shuffle=False)

#-------------[ MODULE CLASS(ES) ]-------------#

class KResult:

    #-------------[ CONSTRUCTOR(S) ]-------------#

    def __init__(self, k: int):
        self.k = k
        self.correct = 0
        self._predictions = []
        self._heap = []

    #-------------[ GENERAL FUNCTION(S) ]-------------#

    def __str__(self):
        return str(self.k)

    def printPredictions(self) -> None:
        for p, e in self._predictions:
            print(f"Predicted: {p}, Expected: {e}")

    def printSummary(self, testSize: int) -> None:
        print(f"{self.k:02}NN | Accuracy: {self.correct} / {testSize} = {self.correct / testSize * 100:.2f}%")

    def fullPrint(self, testSize: int) -> None:
        print(f"k = {str(self)}")
        self.printPredictions()
        self.printSummary(testSize)

    #-------------[ TEST INSTANCE SPECIFIC FUNCTION(S) ]-------------#
    
    @property
    def labelCounts(self) -> dict:
        labelCounts = {}
        for i in self._heap:
            if(i[1] in labelCounts):
                labelCounts[i[1]] += 1
            else:
                labelCounts[i[1]] = 1
        return labelCounts
    
    def heappush(self, distance, label):

        if(len(self._heap) < self.k):
            heapq.heappush(self._heap, (-distance, label))

        if(len(self._heap) >= self.k and abs(self._heap[0][0]) > distance):
            heapq.heappop(self._heap)
            heapq.heappush(self._heap, (-distance, label))

    def clearHeap(self):

        self._heap = []

    def prediction(self, expected):
        maxCount = 0
        predicted = 10

        lCounts = self.labelCounts
        for l in lCounts:
            if(lCounts[l] > maxCount):
                predicted = l
                maxCount = lCounts[l]

        self._predictions.append((predicted, expected))
        if(predicted == expected):
            self.correct += 1

        return predicted

#-------------[ MODULE FUNCTION(S) ]-------------#

def kEval(ks: list[KResult]) -> float:

    i = 0
    for image, label in testSet:

        j = 0
        for tImage, tLabel in trainSet:

            distance = torch.norm(image - tImage)
            
            for k in ks:
                k.heappush(distance, tLabel)

            j += 1

        for k in ks:
            k.prediction(label)
            k.clearHeap()

        i += 1

    for k in ks:
        k.fullPrint(len(testSet))

    for k in ks:
        k.printSummary(len(testSet))
