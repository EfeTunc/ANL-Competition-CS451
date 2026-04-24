# ANAC 2026 – Automated Negotiation League (ANL) Agent

This repository contains our implementation of an automated negotiation agent developed for the **ANAC 2026 Automated Negotiation League (ANL)** using the **NegMAS framework**.

## 🚀 Project Overview

The goal of this project is to design and implement a negotiation agent capable of:

* Generating effective bidding strategies
* Modeling opponent preferences and behavior
* Deciding when to accept or reject offers
* Applying **deception strategies** to mislead opponent models

## 🧠 Agent Components

Our agent consists of three main components:

### 1. Bidding Strategy

Determines which offers to propose during negotiation.

### 2. Acceptance Strategy

Decides whether to accept an incoming offer based on:

* Utility thresholds
* Time pressure
* Opponent behavior

### 3. Opponent Model

Estimates opponent preferences using observed bids.

### 4. Deception Strategy (ANL)

Implements techniques to mislead the opponent’s estimation of our utility function.

## ⚙️ Setup

### Install dependencies

```bash
pip install -e .
```

### Run a single negotiation

```bash
anl2026 run
```

### Run tournament

```bash
anl2026 tournament
```

## 📊 Evaluation Metrics

* Individual utility
* Social welfare
* Nash distance
* Agreement rate
* Deception score

## 📁 Project Structure

```
agent/             # Core negotiation agent implementation
experiments/       # Experiment results and logs
docs/              # Notes and report materials
```

## 🏆 Competition

This agent is developed for **ANAC 2026**, an international competition in automated negotiation.

## 👥 Team

* emşah

## 📌 Notes

* Built with Python & NegMAS
* Designed for bilateral negotiation scenarios
* Focus on strategic and adaptive negotiation behavior
