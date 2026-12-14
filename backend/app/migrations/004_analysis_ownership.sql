ALTER TABLE analyses ADD COLUMN user_id UUID REFERENCES users(id);
CREATE INDEX analyses_user_history ON analyses (user_id, created_at DESC, id DESC);
