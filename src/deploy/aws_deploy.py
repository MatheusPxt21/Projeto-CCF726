"""
Implantação da API na AWS (AWS Academy Learner Lab): imagem no ECR + EC2 com Docker.

Arquitetura (simples de propósito):

    docker build (local) --push--> ECR "realocacao-api"
                                     |
    EC2 t3.small (Amazon Linux 2023, perfil LabInstanceProfile)
      └─ serviço systemd: a cada boot faz login no ECR, baixa a imagem mais
         recente e roda o contêiner na porta 80 -> http://<IP>/docs

Não usa SSH nem chave PEM: a instância se configura sozinha pelo user-data.
No Learner Lab a EC2 é PARADA quando a sessão termina; ao reabrir o lab ela
volta e o serviço sobe a API sozinho. O Elastic IP mantém o endereço fixo.

Uso (a partir da raiz, com o venv e o .env do Learner Lab válidos):
    python -m src.deploy.aws_deploy imagem     # build + push da imagem para o ECR
    python -m src.deploy.aws_deploy instancia  # cria (ou religa) a EC2 e espera a API responder
    python -m src.deploy.aws_deploy atualizar  # reinicia a EC2 para baixar a imagem nova do ECR
    python -m src.deploy.aws_deploy status
    python -m src.deploy.aws_deploy destruir   # apaga EC2, Elastic IP, security group e repositório
"""
import argparse
import base64
import subprocess
import sys
import time
import urllib.request

import boto3
from dotenv import load_dotenv

NOME = "realocacao-api"
TIPO_INSTANCIA = "t3.small"
PERFIL = "LabInstanceProfile"
AMI_SSM = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
TAG = [{"Key": "Name", "Value": NOME}, {"Key": "Projeto", "Value": "CCF726"}]

USER_DATA = """#!/bin/bash
set -e
dnf install -y docker
systemctl enable --now docker
cat > /usr/local/bin/realocacao-start.sh <<'EOF'
#!/bin/bash
set -e
aws ecr get-login-password --region {regiao} | docker login --username AWS --password-stdin {registro}
docker pull {imagem}
docker rm -f realocacao || true
docker run -d --name realocacao --restart unless-stopped -p 80:8000 {imagem}
docker image prune -f
EOF
chmod +x /usr/local/bin/realocacao-start.sh
cat > /etc/systemd/system/realocacao.service <<'EOF'
[Unit]
Description=API de realocacao (CCF726)
After=docker.service network-online.target
Wants=network-online.target
Requires=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/bin/realocacao-start.sh
Restart=on-failure
RestartSec=15

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now realocacao.service
"""


def _sessao():
    load_dotenv()
    return boto3.session.Session()


def _run(cmd, **kw):
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def _repositorio(ecr) -> str:
    try:
        return ecr.describe_repositories(repositoryNames=[NOME])["repositories"][0]["repositoryUri"]
    except ecr.exceptions.RepositoryNotFoundException:
        print(f"Criando repositório ECR {NOME}...")
        return ecr.create_repository(repositoryName=NOME, tags=TAG)["repository"]["repositoryUri"]


def publicar_imagem(s):
    ecr = s.client("ecr")
    uri = _repositorio(ecr)
    registro = uri.split("/")[0]
    print("Build da imagem local...")
    _run(["docker", "build", "-t", f"{NOME}:latest", "."])
    tok = ecr.get_authorization_token()["authorizationData"][0]["authorizationToken"]
    senha = base64.b64decode(tok).decode().split(":", 1)[1]
    print(f"Login no ECR ({registro})...")
    subprocess.run(["docker", "login", "--username", "AWS", "--password-stdin", registro],
                   input=senha.encode(), check=True, capture_output=True)
    _run(["docker", "tag", f"{NOME}:latest", f"{uri}:latest"])
    _run(["docker", "push", f"{uri}:latest"])
    print(f"Imagem publicada: {uri}:latest")
    return uri


def _instancia(ec2):
    r = ec2.describe_instances(Filters=[
        {"Name": "tag:Name", "Values": [NOME]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}])
    inst = [i for res in r["Reservations"] for i in res["Instances"]]
    return inst[0] if inst else None


def _security_group(ec2) -> str:
    vpc = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"][0]["VpcId"]
    gs = ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [f"{NOME}-sg"]},
                                              {"Name": "vpc-id", "Values": [vpc]}])["SecurityGroups"]
    if gs:
        return gs[0]["GroupId"]
    print("Criando security group (HTTP 80 liberado)...")
    gid = ec2.create_security_group(GroupName=f"{NOME}-sg", VpcId=vpc,
                                    Description="API de realocacao CCF726 - HTTP publico")["GroupId"]
    ec2.authorize_security_group_ingress(GroupId=gid, IpPermissions=[{
        "IpProtocol": "tcp", "FromPort": 80, "ToPort": 80, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]}])
    ec2.create_tags(Resources=[gid], Tags=TAG)
    return gid


def _elastic_ip(ec2, instance_id):
    eips = ec2.describe_addresses(Filters=[{"Name": "tag:Name", "Values": [NOME]}])["Addresses"]
    if eips:
        eip = eips[0]
    else:
        try:
            eip = ec2.allocate_address(Domain="vpc", TagSpecifications=[
                {"ResourceType": "elastic-ip", "Tags": TAG}])
        except Exception as e:  # o Learner Lab pode limitar Elastic IPs
            print(f"[AVISO] Elastic IP indisponível ({e}); usando o IP público dinâmico.")
            return None
    if eip.get("InstanceId") != instance_id:
        ec2.associate_address(AllocationId=eip["AllocationId"], InstanceId=instance_id)
    return eip["PublicIp"]


def _esperar_api(ip, timeout=600):
    url = f"http://{ip}/saude"
    print(f"Aguardando a API responder em {url} (instala Docker e baixa a imagem; ~3-5 min)...")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                print(f"  {r.read().decode()}  ({time.time() - t0:.0f}s)")
                return True
        except Exception:
            time.sleep(10)
    print("[AVISO] A API não respondeu no tempo limite; confira no console da EC2 (Get system log).")
    return False


def criar_instancia(s):
    ec2 = s.client("ec2")
    uri = _repositorio(s.client("ecr"))
    inst = _instancia(ec2)
    if inst is None:
        ami = s.client("ssm").get_parameter(Name=AMI_SSM)["Parameter"]["Value"]
        ud = USER_DATA.format(regiao=s.region_name, registro=uri.split("/")[0], imagem=f"{uri}:latest")
        print(f"Criando EC2 {TIPO_INSTANCIA} ({ami})...")
        inst = ec2.run_instances(
            ImageId=ami, InstanceType=TIPO_INSTANCIA, MinCount=1, MaxCount=1, UserData=ud,
            IamInstanceProfile={"Name": PERFIL}, SecurityGroupIds=[_security_group(ec2)],
            MetadataOptions={"HttpTokens": "required"},
            TagSpecifications=[{"ResourceType": "instance", "Tags": TAG},
                               {"ResourceType": "volume", "Tags": TAG}])["Instances"][0]
    elif inst["State"]["Name"] in ("stopped", "stopping"):
        ec2.get_waiter("instance_stopped").wait(InstanceIds=[inst["InstanceId"]])
        print("Religando a EC2 existente...")
        ec2.start_instances(InstanceIds=[inst["InstanceId"]])
    iid = inst["InstanceId"]
    ec2.get_waiter("instance_running").wait(InstanceIds=[iid])
    ip = _elastic_ip(ec2, iid) or ec2.describe_instances(InstanceIds=[iid])[
        "Reservations"][0]["Instances"][0]["PublicIpAddress"]
    print(f"EC2 {iid} rodando em {ip}")
    if _esperar_api(ip):
        print(f"\nAPI no ar:  http://{ip}/docs   |   POST http://{ip}/recomendar")


def atualizar(s):
    ec2 = s.client("ec2")
    inst = _instancia(ec2)
    if not inst or inst["State"]["Name"] != "running":
        sys.exit("Instância não está rodando; use o comando 'instancia'.")
    print("Reiniciando a EC2 para baixar a imagem mais recente do ECR...")
    ec2.reboot_instances(InstanceIds=[inst["InstanceId"]])
    time.sleep(30)
    status(s)


def status(s):
    ec2 = s.client("ec2")
    inst = _instancia(ec2)
    if not inst:
        print("Nenhuma instância da API encontrada.")
        return
    inst = ec2.describe_instances(InstanceIds=[inst["InstanceId"]])["Reservations"][0]["Instances"][0]
    ip = inst.get("PublicIpAddress")
    print(f"{inst['InstanceId']}: {inst['State']['Name']} | IP: {ip}")
    if ip:
        _esperar_api(ip, timeout=300)
        print(f"Documentação: http://{ip}/docs")


def destruir(s):
    ec2, ecr = s.client("ec2"), s.client("ecr")
    inst = _instancia(ec2)
    for eip in ec2.describe_addresses(Filters=[{"Name": "tag:Name", "Values": [NOME]}])["Addresses"]:
        if "AssociationId" in eip:
            ec2.disassociate_address(AssociationId=eip["AssociationId"])
        ec2.release_address(AllocationId=eip["AllocationId"])
        print(f"Elastic IP {eip['PublicIp']} liberado")
    if inst:
        ec2.terminate_instances(InstanceIds=[inst["InstanceId"]])
        print(f"Encerrando {inst['InstanceId']}...")
        ec2.get_waiter("instance_terminated").wait(InstanceIds=[inst["InstanceId"]])
    for g in ec2.describe_security_groups(Filters=[{"Name": "group-name", "Values": [f"{NOME}-sg"]}])["SecurityGroups"]:
        ec2.delete_security_group(GroupId=g["GroupId"])
        print(f"Security group {g['GroupId']} apagado")
    try:
        ecr.delete_repository(repositoryName=NOME, force=True)
        print(f"Repositório ECR {NOME} apagado")
    except ecr.exceptions.RepositoryNotFoundException:
        pass


def main():
    p = argparse.ArgumentParser(description="Implantação da API na AWS (ECR + EC2).")
    p.add_argument("acao", choices=["imagem", "instancia", "atualizar", "status", "destruir"])
    a = p.parse_args()
    s = _sessao()
    {"imagem": publicar_imagem, "instancia": criar_instancia, "atualizar": atualizar,
     "status": status, "destruir": destruir}[a.acao](s)


if __name__ == "__main__":
    main()
