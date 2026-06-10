
def accuracy(output, labels):
    #comp accuracy for eval
    predicted = output.argmax(dim=1)
    correct = (predicted == labels).sum().item()
    return correct / labels.size(0)