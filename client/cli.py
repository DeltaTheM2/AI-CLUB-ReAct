import argparse
import requests

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080/chat")
    args = p.parse_args()

    history = []
    print("Type your message. Ctrl+C to exit.")
    while True:
        try:
            msg = input("> ").strip()
        except KeyboardInterrupt:
            print("\nbye")
            return
        if not msg:
            continue
        r = requests.post(args.url, json={"message": msg, "history": history})
        r.raise_for_status()
        data = r.json()
        print(data["answer"])
        history = data.get("messages", [])[-6:]

if __name__ == "__main__":
    main()