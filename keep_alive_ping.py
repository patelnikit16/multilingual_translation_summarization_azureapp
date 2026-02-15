import requests
import time

# Set your web application's URL here
url = "https://translation-summarization.azurewebsites.net" 
def ping_website():
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            print(f"Successfully pinged {url}")
        else:
            print(f"Received unexpected status code {response.status_code} from {url}")
    except requests.exceptions.RequestException as e:
        print(f"Error pinging {url}: {e}")

# Ping every 5 minutes (300 seconds)
ping_interval = 300

print("Starting periodic ping to keep the app alive.")
while True:
    ping_website()
    time.sleep(ping_interval)
