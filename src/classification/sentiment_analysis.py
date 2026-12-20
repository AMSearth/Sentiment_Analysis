from transformers import pipeline


class Analyzer:
    def __init__(self):
        self.classifer = pipeline(
            'zero-shot-classification', model="typeform/distilbert-base-uncased-mnli")

    def sentiment_analysis(self, txt):
        labels = ['positive', 'negative', 'neutral']
        res = self.classifer(txt, candidate_labels=labels)
        return res


def main():
    analyzer = Analyzer()
    response = analyzer.sentiment_analysis("Movie was good")
    print(response)


if __name__ == '__main__':
    main()
