
import axios from "axios";

const api = axios.create({
  baseURL: "http://localhost:8000",
});

export const getMetrics = async () => {
  const response = await api.get("/metrics");
  return response.data;
};

export const predictSentiment = async (text: string) => {
  const response = await api.post("/predict", {
    text,
  });

  return response.data;
};
