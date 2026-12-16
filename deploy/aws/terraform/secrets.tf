# The app reads DOCAGENT_DATABASE_URL, DOCAGENT_API_KEY and the LLM key from Secrets Manager,
# injected by ECS as environment variables. Nothing secret is in the image or the task definition.
resource "aws_secretsmanager_secret" "database_url" {
  name = "${var.project}/database-url"
}

resource "aws_secretsmanager_secret_version" "database_url" {
  secret_id     = aws_secretsmanager_secret.database_url.id
  secret_string = "postgresql://docagent:${random_password.db.result}@${aws_db_instance.db.address}:5432/docagent"
}

resource "random_password" "api_key" {
  length  = 40
  special = false
}

resource "aws_secretsmanager_secret" "api_key" {
  name = "${var.project}/api-key"
}

resource "aws_secretsmanager_secret_version" "api_key" {
  secret_id     = aws_secretsmanager_secret.api_key.id
  secret_string = random_password.api_key.result
}

# Created empty; set the value out of band so it never appears in Terraform state:
#   aws secretsmanager put-secret-value --secret-id docagent/llm-api-key --secret-string "$KEY"
resource "aws_secretsmanager_secret" "llm_api_key" {
  name = "${var.project}/llm-api-key"
}
