output "queue_url" {
  value       = aws_sqs_queue.queries.url
  description = "Set as QUEUE_URL for gateway.py / loadgen.py"
}

output "code_bucket" {
  value       = aws_s3_bucket.code.id
  description = "Holds the worker code bundle"
}

output "asg_name" {
  value = aws_autoscaling_group.workers.name
}

output "dashboard" {
  value = "https://${var.region}.console.aws.amazon.com/cloudwatch/home?region=${var.region}#dashboards:name=${aws_cloudwatch_dashboard.main.dashboard_name}"
}
