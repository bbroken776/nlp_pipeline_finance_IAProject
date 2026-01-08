import json
import os
import re
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import seaborn as sns
import pandas as pd
from collections import Counter


matplotlib.rcParams['toolbar'] = 'None'


try:
    import PyQt6
    matplotlib.use("QtAgg")
except ImportError:
    pass

INPUT_ARTICLE_DIRECTORY = "noticias_financas"
JSON_FILE = os.path.join(INPUT_ARTICLE_DIRECTORY, "corpus_data.json")

sns.set(style="whitegrid")


def maximize_fig(fig):
    try:
        manager = fig.canvas.manager
        if hasattr(manager, "window"):
            if hasattr(manager.window, "showMaximized"):
                manager.window.showMaximized()
            elif hasattr(manager.window, "state"):
                manager.window.state("zoomed")
    except Exception:
        pass


def load_json():
    if not os.path.exists(JSON_FILE):
        print(f"Error: {JSON_FILE} not found. Run the pipeline first.")
        return [], None
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    articles = [d for d in data if d["filename"] != "CORPUS_META" and d["filename"] != "CORPUS_FULL"]
    meta = next((d for d in data if d["filename"] == "CORPUS_META"), None)
    
    def get_id(name):
        match = re.search(r'(\d+)', name)
        if match:
            return int(match.group(1))
        return 99999
            
    articles.sort(key=lambda x: get_id(x["filename"]))
    return articles, meta


LAYOUT_PARAMS = {
    "top": 0.90,
    "bottom": 0.15,
    "left": 0.08,
    "right": 0.92,
    "hspace": 0.3,
    "wspace": 0.3
}


class NavigationController:
    def __init__(self, articles, plot_callback):
        self.articles = articles
        self.idx = 0
        self.plot_callback = plot_callback
        
        self.fig = plt.figure(figsize=(12, 8))
        maximize_fig(self.fig)
        
        ax_prev = plt.axes([0.35, 0.02, 0.08, 0.05])
        ax_home = plt.axes([0.46, 0.02, 0.08, 0.05])
        ax_next = plt.axes([0.57, 0.02, 0.08, 0.05])
        
        self.btn_prev = Button(ax_prev, '< Prev', color='lightgray', hovercolor='0.9')
        self.btn_home = Button(ax_home, 'Home', color='lightgray', hovercolor='0.9')
        self.btn_next = Button(ax_next, 'Next >', color='lightgray', hovercolor='0.9')
        
        self.btn_prev.on_clicked(self.prev_action)
        self.btn_home.on_clicked(self.home_action)
        self.btn_next.on_clicked(self.next_action)
        
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        
        self.draw()
        plt.show()

    def draw(self):
        button_axes = [self.btn_prev.ax, self.btn_home.ax, self.btn_next.ax]
        
        for ax in self.fig.axes:
            if ax not in button_axes:
                self.fig.delaxes(ax)
        
        article = self.articles[self.idx]
        self.plot_callback(self.fig, article, self.idx, len(self.articles))
        self.fig.canvas.draw()

    def next_action(self, event):
        self.idx = (self.idx + 1) % len(self.articles)
        self.draw()

    def prev_action(self, event):
        self.idx = (self.idx - 1) % len(self.articles)
        self.draw()
        
    def home_action(self, event):
        self.idx = 0
        self.draw()

    def on_key(self, event):
        if event.key == 'right':
            self.next_action(None)
        elif event.key == 'left':
            self.prev_action(None)
        elif event.key == 'home':
            self.home_action(None)
        elif event.key == 'escape':
            plt.close(self.fig)


def plot_sentiment(fig, article, idx, total):
    gs = fig.add_gridspec(1, 1, **LAYOUT_PARAMS)
    ax = fig.add_subplot(gs[0, 0])
    
    timeline = article.get("deep_analysis", {}).get("sentiment_timeline", [])
    filename = article.get("filename", "Unknown")

    if not timeline:
        ax.text(0.5, 0.5, "No sentiment data available", ha='center', fontsize=12)
        ax.set_title(f"[{idx+1}/{total}] {filename}")
        return

    ax.plot(timeline, marker='o', linestyle='-', color='purple', alpha=0.3, label='Raw Score')
    ax.axhline(0, color='black', linewidth=1, linestyle='--')
    
    if len(timeline) > 4:
        series = pd.Series(timeline)
        smooth = series.rolling(window=max(2, len(timeline)//5), center=True).mean()
        ax.plot(smooth, color='crimson', linewidth=2.5, label='Trend')

    ax.legend()
    ax.set_title(f"[{idx+1}/{total}] Sentiment Evolution: {filename}", fontsize=14)
    ax.set_xlabel("Sentence Sequence")
    ax.set_ylabel("Polarity")
    ax.grid(True, alpha=0.3)


def plot_keywords(fig, article, idx, total):
    gs = fig.add_gridspec(1, 2, **LAYOUT_PARAMS)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    
    freq = article.get("deep_analysis", {}).get("top_frequency_lemmas", [])
    tfidf = article.get("deep_analysis", {}).get("top_tfidf_keywords", [])
    filename = article.get("filename", "Unknown")

    if freq:
        words, counts = zip(*freq)
        ax1.barh(words[::-1], counts[::-1], color='skyblue')
        ax1.set_title("Most Frequent (Raw Count)")
        ax1.set_xlabel("Count")
    else:
        ax1.text(0.5, 0.5, "No Data", ha='center')

    if tfidf:
        words_t, scores_t = zip(*tfidf)
        ax2.barh(words_t[::-1], scores_t[::-1], color='coral')
        ax2.set_title("Most Distinctive (TF-IDF)")
        ax2.set_xlabel("Score")
    else:
        ax2.text(0.5, 0.5, "No Data", ha='center')

    fig.suptitle(f"[{idx+1}/{total}] Keyword Analysis: {filename}", fontsize=16)


def plot_ner(fig, article, idx, total):
    ner = article.get("deep_analysis", {}).get("ner_data", {})
    filename = article.get("filename", "Unknown")
    
    ner = {k: v for k, v in ner.items() if v}
    
    if not ner:
        gs = fig.add_gridspec(1, 1, **LAYOUT_PARAMS)
        ax = fig.add_subplot(gs[0, 0])
        ax.text(0.5, 0.5, "No Named Entities found.", ha='center', fontsize=12)
        ax.axis('off')
        fig.suptitle(f"[{idx+1}/{total}] NER: {filename}", fontsize=16)
        return

    labels = list(ner.keys())
    n_cols = len(labels)
    
    gs = fig.add_gridspec(1, n_cols, **LAYOUT_PARAMS)
    
    for i, label in enumerate(labels):
        ax = fig.add_subplot(gs[0, i])
        items = ner[label]
        names, counts = zip(*items)
        ax.barh(names[::-1], counts[::-1], color="mediumseagreen")
        ax.set_title(label)
    
    fig.suptitle(f"[{idx+1}/{total}] Named Entities: {filename}", fontsize=16)


def view_heatmap(meta):
    if not meta:
        print("No similarity data.")
        return

    matrix = meta["similarity_matrix"]
    names = [n.replace("noticia_", "N").replace(".txt", "") for n in meta["filenames_order"]] 

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(1, 1, **LAYOUT_PARAMS)
    ax = fig.add_subplot(gs[0, 0])
    
    maximize_fig(fig)
    
    sns.heatmap(matrix, annot=True, fmt=".2f", xticklabels=names, yticklabels=names, cmap="coolwarm", ax=ax)
    ax.set_title("Corpus Similarity Heatmap (Cosine Similarity)", fontsize=16)
    
    plt.show()


def view_themes_graph(articles):
    if not articles:
        return

    themes = [a.get("metrics", {}).get("theme", "undefined") for a in articles]
    counts = Counter(themes)
    
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(1, 2, **LAYOUT_PARAMS)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    
    maximize_fig(fig)

    labels = list(counts.keys())
    sizes = list(counts.values())
    
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140, colors=sns.color_palette("pastel"))
    ax1.set_title("Theme Distribution (Pie)")

    sns.barplot(x=labels, y=sizes, ax=ax2, palette="pastel")
    ax2.set_title("Article Count per Theme")
    ax2.set_ylabel("Count")
    
    fig.suptitle("Corpus Theme Analysis", fontsize=16)
    plt.show()


def launch_visual_menu():
    articles, meta = load_json()
    if not articles:
        print("No data found. Run pipeline first.")
        return

    while True:
        print("\n=== DEEP ANALYSIS MENU ===")
        print("1. Sentiment Evolution (Line Chart) [Cycle]")
        print("2. Keywords: Frequency vs TF-IDF [Cycle]")
        print("3. Named Entities Dashboard [Cycle]")
        print("4. Corpus Similarity Heatmap")
        print("5. Theme Distribution Graph")
        print("0. Exit")
        
        choice = input("\nChoice: ").strip()
        
        if choice == "1":
            print("\n>> Use Footer Buttons (Bottom Center) or Arrow Keys to navigate.")
            NavigationController(articles, plot_sentiment)
        elif choice == "2":
            print("\n>> Use Footer Buttons (Bottom Center) or Arrow Keys to navigate.")
            NavigationController(articles, plot_keywords)
        elif choice == "3":
            print("\n>> Use Footer Buttons (Bottom Center) or Arrow Keys to navigate.")
            NavigationController(articles, plot_ner)
        elif choice == "4":
            view_heatmap(meta)
        elif choice == "5":
            view_themes_graph(articles)
        elif choice == "0":
            print("Exiting.")
            break
        else:
            print("Invalid option.")

if __name__ == "__main__":
    launch_visual_menu()
