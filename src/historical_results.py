"""Original manually entered counts, Figure 36; not a new evaluation."""
def metrics(tp, fp, fn):
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return precision, recall, 2 * precision * recall / (precision + recall)

if __name__ == '__main__':
    for label, counts in [('Speaking', (91, 6, 2)), ('Silence', (42, 2, 6))]:
        precision, recall, f1 = metrics(*counts)
        print(label, 'Precision:', precision, 'Recall:', recall, 'F1-score:', f1)
