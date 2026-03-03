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

#-------------[ MODULE FUNCTION(S) ]-------------#

def kEval(k: int) -> float:

    print(f"k = {k}")

    correct = 0
    for image, label in testSet:

        topK = []

        for i in range(len(trainSet)):
            distance = torch.norm(image - trainSet[i][0])
            if(i < k):
                heapq.heappush(topK, (-distance, trainSet[i][1]))
            if(i >= k and abs(topK[0][0]) > distance):
                heapq.heappop(topK)
                heapq.heappush(topK, (-distance, trainSet[i][1]))

        labelCounts = {}
        for i in range(k):
            if(topK[i][1] in labelCounts):
                labelCounts[topK[i][1]] += 1
            else:
                labelCounts[topK[i][1]] = 1

        maxCount = 0
        maxLabel = 10
        for l in labelCounts:
            if(labelCounts[l] > maxCount):
                maxLabel = l
                maxCount = labelCounts[l]

        print(f"Predicted: {maxLabel}, Actual: {label}")

        correct += (1 if maxLabel == label else 0)

    print(f"Correct: {correct}, Test Size: {len(testSet)}")
    return correct / len(testSet)

def kEvals(ks: list[int]|tuple[int]) -> int:
    """
    Returns the most accurate k given a set of k's to test.
    """

    results = []
    
    for k in ks:
        results.append(kEval(k))
    optimal = ks[max(range(len(results)), key=results.__getitem__)]

    for k, r in zip(ks, results):
        print(f"{k}-NN resulted in an accuracy of... {r:.5f}")
    print(optimal)

    return optimal
