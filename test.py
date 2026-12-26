from app.configs.loader import load_config

cfg = load_config()

print(cfg.model.n_layers)