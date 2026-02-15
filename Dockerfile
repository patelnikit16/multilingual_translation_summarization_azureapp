FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir ctranslate2

# Copy the images folder to the container
COPY images/ images/
COPY . .

# Make the start script executable
RUN chmod +x start.sh

EXPOSE 8503

# Run the start script
CMD ["./start.sh"]
