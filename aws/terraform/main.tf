terraform {
  required_version = ">= 1.5"
  required_providers {
    aws     = { source = "hashicorp/aws", version = "~> 5.0" }
    archive = { source = "hashicorp/archive", version = "~> 2.4" }
  }
}

provider "aws" {
  region = var.region
}

data "aws_caller_identity" "me" {}
data "aws_vpc" "default" { default = true }
data "aws_subnets" "default" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }
}
data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# ---------------------------------------------------------------- queue (the "traffic")
resource "aws_sqs_queue" "dlq" {
  name                      = "${var.name}-queries-dlq"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "queries" {
  name                       = "${var.name}-queries"
  visibility_timeout_seconds = 300
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.dlq.arn
    maxReceiveCount     = 3
  })
}

# ---------------------------------------------------------------- code bundles in S3
resource "aws_s3_bucket" "code" {
  bucket        = "${var.name}-code-${data.aws_caller_identity.me.account_id}-${var.region}"
  force_destroy = true
}

data "archive_file" "worker" {
  type        = "zip"
  source_dir  = "${path.module}/../build/worker"
  output_path = "${path.module}/worker.zip"
}

resource "aws_s3_object" "worker" {
  bucket = aws_s3_bucket.code.id
  key    = "worker.zip"
  source = data.archive_file.worker.output_path
  etag   = data.archive_file.worker.output_md5
}

# model.pkl stays with the gateway (your app server); workers do not need it

# ---------------------------------------------------------------- worker instances (ASG)
resource "aws_iam_role" "worker" {
  name = "${var.name}-worker"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "ec2.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy" "worker" {
  role = aws_iam_role.worker.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes", "sqs:ChangeMessageVisibility"], Resource = aws_sqs_queue.queries.arn },
      { Effect = "Allow", Action = ["s3:GetObject"], Resource = "${aws_s3_bucket.code.arn}/*" },
      { Effect = "Allow", Action = ["cloudwatch:PutMetricData"], Resource = "*" },
    ]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.worker.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore" # shell access without SSH
}

resource "aws_iam_instance_profile" "worker" {
  name = "${var.name}-worker"
  role = aws_iam_role.worker.name
}

resource "aws_security_group" "worker" {
  name   = "${var.name}-worker"
  vpc_id = data.aws_vpc.default.id
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  # no inbound rules: workers only pull from SQS
}

resource "aws_launch_template" "worker" {
  name_prefix            = "${var.name}-worker-"
  image_id               = data.aws_ssm_parameter.al2023.value
  instance_type          = var.instance_type
  vpc_security_group_ids = [aws_security_group.worker.id]
  iam_instance_profile { name = aws_iam_instance_profile.worker.name }
  metadata_options {
    http_tokens   = "required" # IMDSv2 only
    http_endpoint = "enabled"
  }
  dynamic "instance_market_options" {
    for_each = var.use_spot ? [1] : []
    content { market_type = "spot" }
  }
  user_data = base64encode(templatefile("${path.module}/user_data.sh.tpl", {
    bucket    = aws_s3_bucket.code.id
    queue_url = aws_sqs_queue.queries.url
    region    = var.region
    worker_md5 = aws_s3_object.worker.etag
  }))
  tag_specifications {
    resource_type = "instance"
    tags          = { Name = "${var.name}-worker" }
  }
}

resource "aws_autoscaling_group" "workers" {
  name                = "${var.name}-workers"
  min_size            = var.min_instances
  max_size            = var.max_instances
  desired_capacity    = var.min_instances
  vpc_zone_identifier = data.aws_subnets.default.ids
  health_check_type   = "EC2"
  default_instance_warmup = 120

  launch_template {
    id      = aws_launch_template.worker.id
    version = "$Latest"
  }
  # The scaler Lambda owns desired_capacity; Terraform must not reset it.
  lifecycle { ignore_changes = [desired_capacity] }
}

# ---------------------------------------------------------------- scaler Lambda (Objective 4)
data "archive_file" "lambda" {
  type        = "zip"
  source_dir  = "${path.module}/../build/lambda"
  output_path = "${path.module}/scaler.zip"
}

resource "aws_iam_role" "scaler" {
  name = "${var.name}-scaler"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{ Effect = "Allow", Principal = { Service = "lambda.amazonaws.com" }, Action = "sts:AssumeRole" }]
  })
}

resource "aws_iam_role_policy" "scaler" {
  role = aws_iam_role.scaler.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      { Effect = "Allow", Action = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"], Resource = "*" },
      { Effect = "Allow", Action = ["sqs:GetQueueAttributes"], Resource = aws_sqs_queue.queries.arn },
      { Effect = "Allow", Action = ["autoscaling:DescribeAutoScalingGroups"], Resource = "*" },
      { Effect = "Allow", Action = ["autoscaling:SetDesiredCapacity"], Resource = aws_autoscaling_group.workers.arn },
      { Effect = "Allow", Action = ["cloudwatch:GetMetricStatistics", "cloudwatch:PutMetricData"], Resource = "*" },
      { Effect = "Allow", Action = ["ssm:GetParameter", "ssm:PutParameter"], Resource = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.me.account_id}:parameter/${var.name}/*" },
    ]
  })
}

resource "aws_lambda_function" "scaler" {
  function_name    = "${var.name}-scaler"
  role             = aws_iam_role.scaler.arn
  runtime          = "python3.12"
  handler          = "scaler_lambda.handler"
  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256
  timeout          = 30
  environment {
    variables = {
      ASG_NAME         = aws_autoscaling_group.workers.name
      QUEUE_URL        = aws_sqs_queue.queries.url
      SSM_PREFIX       = "/${var.name}"
      VCPUS            = tostring(var.vcpus)
      MIN_INSTANCES    = tostring(var.min_instances)
      MAX_INSTANCES    = tostring(var.max_instances)
      METRIC_NAMESPACE = "DQP"
      DRY_RUN          = var.dry_run ? "1" : "0"
    }
  }
}

resource "aws_cloudwatch_event_rule" "every_minute" {
  name                = "${var.name}-scaler-tick"
  schedule_expression = "rate(1 minute)"
}

resource "aws_cloudwatch_event_target" "scaler" {
  rule = aws_cloudwatch_event_rule.every_minute.name
  arn  = aws_lambda_function.scaler.arn
}

resource "aws_lambda_permission" "events" {
  statement_id  = "AllowEventBridge"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.scaler.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.every_minute.arn
}

# ---------------------------------------------------------------- monitoring + cost guard
resource "aws_sns_topic" "alerts" {
  name = "${var.name}-alerts"
}

resource "aws_sns_topic_subscription" "email" {
  count     = var.alarm_email == "" ? 0 : 1
  topic_arn = aws_sns_topic.alerts.arn
  protocol  = "email"
  endpoint  = var.alarm_email
}

resource "aws_cloudwatch_metric_alarm" "at_max" {
  alarm_name          = "${var.name}-at-max-capacity"
  namespace           = "DQP"
  metric_name         = "DesiredInstances"
  statistic           = "Maximum"
  period              = 300
  evaluation_periods  = 3
  threshold           = var.max_instances
  comparison_operator = "GreaterThanOrEqualToThreshold"
  alarm_actions       = [aws_sns_topic.alerts.arn]
  treat_missing_data  = "notBreaching"
}

resource "aws_cloudwatch_dashboard" "main" {
  dashboard_name = "${var.name}-scaling"
  dashboard_body = jsonencode({
    widgets = [
      { type = "metric", x = 0, y = 0, width = 12, height = 6, properties = {
        title = "Queue backlog", region = var.region, stat = "Maximum", period = 60,
        metrics = [["AWS/SQS", "ApproximateNumberOfMessagesVisible", "QueueName", aws_sqs_queue.queries.name]] } },
      { type = "metric", x = 12, y = 0, width = 12, height = 6, properties = {
        title = "Instances: desired vs in service", region = var.region, period = 60,
        metrics = [["DQP", "DesiredInstances", { stat = "Maximum" }],
        ["AWS/AutoScaling", "GroupInServiceInstances", "AutoScalingGroupName", aws_autoscaling_group.workers.name, { stat = "Maximum" }]] } },
      { type = "metric", x = 0, y = 6, width = 12, height = 6, properties = {
        title = "Query latency (s)", region = var.region, period = 60,
        metrics = [["DQP", "QueryLatency", { stat = "p95" }], ["DQP", "QueryLatency", { stat = "Average" }]] } },
      { type = "metric", x = 12, y = 6, width = 12, height = 6, properties = {
        title = "SLA violation rate and scaler headroom", region = var.region, period = 60,
        metrics = [["DQP", "SlaViolation", { stat = "Average" }], ["DQP", "Headroom", { stat = "Average", yAxis = "right" }]] } },
    ]
  })
}
