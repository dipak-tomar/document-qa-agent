output "api_url" {
  value = "http://${aws_lb.app.dns_name}"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "api_key_secret_name" {
  value = aws_secretsmanager_secret.api_key.name
}
