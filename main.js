const carCanvas=document.getElementById("carCanvas");
carCanvas.width=200;

const carCtx = carCanvas.getContext("2d");

const road=new Road(carCanvas.width/2,carCanvas.width*0.9);
const params=new URLSearchParams(window.location.search);
const pythonMode=params.get("mode")==="python";
const policyMode=params.get("mode")==="policy";
const externalMode=pythonMode||policyMode;
const statusText=pythonMode
    ?"Python bridge mode active. Waiting for reset/step commands."
    :policyMode
        ?"Policy mode active. Waiting for Python policy server."
        :"Manual mode active. Use arrow keys to drive.";
const playerCar=new Car(road.getLaneCenter(1),100,30,50,externalMode?"EXTERNAL":"KEYS");
const maxEpisodeSteps=1000;
const actionRepeatFrames=4;
let episodeStepCount=0;
let episodeScore=0;
let policyAction=0;
let policyFrameCounter=0;
let latestPolicyInfo=null;

document.getElementById("status").textContent=statusText;

let traffic=createTraffic();
const simulation={
    resetForPython,
    stepForPython
};
const pythonBridge=externalMode?new PythonBridgeController(simulation):null;

if(pythonBridge&&pythonMode){
    pythonBridge.start();
}

animate();

function createTraffic(){
    return [
        new Car(road.getLaneCenter(1),-100,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(0),-300,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(2),-300,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(0),-500,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(1),-500,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(1),-700,30,50,"DUMMY",2),
        new Car(road.getLaneCenter(2),-700,30,50,"DUMMY",2),
    ];
}

function resetSimulation(){
    playerCar.x=road.getLaneCenter(1);
    playerCar.y=100;
    playerCar.speed=0;
    playerCar.angle=0;
    playerCar.damaged=false;
    playerCar.controls.forward=false;
    playerCar.controls.left=false;
    playerCar.controls.right=false;
    playerCar.controls.reverse=false;
    episodeStepCount=0;
    episodeScore=0;
    policyAction=0;
    policyFrameCounter=0;

    traffic=createTraffic();
    playerCar.update(road.borders,traffic);
    document.getElementById("status").textContent=statusText;
}

function getState(){
    const sensorState=playerCar.sensor.readings.map(reading=>
        reading?1-reading.offset:0
    );
    const lateralOffset=(playerCar.x-road.x)/(road.width/2);
    const normalizedSpeed=playerCar.speed/playerCar.maxSpeed;
    const headingSin=Math.sin(playerCar.angle);
    const headingCos=Math.cos(playerCar.angle);
    const centeredness=1-Math.min(Math.abs(lateralOffset),1);
    return [...sensorState,lateralOffset,normalizedSpeed,headingSin,headingCos,centeredness];
}

function applyAction(action){
    playerCar.controls.forward=false;
    playerCar.controls.left=false;
    playerCar.controls.right=false;
    playerCar.controls.reverse=false;

    switch(action){
        case 1:
            playerCar.controls.forward=true;
            break;
        case 2:
            playerCar.controls.left=true;
            break;
        case 3:
            playerCar.controls.right=true;
            break;
        case 4:
            playerCar.controls.forward=true;
            playerCar.controls.left=true;
            break;
        case 5:
            playerCar.controls.forward=true;
            playerCar.controls.right=true;
            break;
        case 6:
            playerCar.controls.reverse=true;
            break;
    }
}

function advanceSimulation(){
    for(let i=0;i<traffic.length;i++){
        traffic[i].update(road.borders,[]);
    }
    playerCar.update(road.borders,traffic);
}

function stepForPython(action){
    const previousY=playerCar.y;
    applyAction(action);
    for(let frame=0;frame<actionRepeatFrames;frame++){
        advanceSimulation();
        if(playerCar.damaged){
            break;
        }
    }

    episodeStepCount++;
    const progress=Math.max(0,previousY-playerCar.y);
    const lateralOffset=Math.abs((playerCar.x-road.x)/(road.width/2));
    const alignmentBonus=Math.max(0,Math.cos(playerCar.angle))*0.05;
    const centerednessBonus=(1-Math.min(lateralOffset,1))*0.05;
    const speedReward=Math.max(0,playerCar.speed)*0.05;
    let reward=progress*0.15+speedReward+alignmentBonus+centerednessBonus-0.02;

    let terminated=false;
    let truncated=false;

    if(playerCar.damaged){
        reward-=10;
        terminated=true;
    }

    if(episodeStepCount>=maxEpisodeSteps){
        truncated=true;
    }

    episodeScore+=reward;

    const status=terminated
        ?"Collision detected. Sending terminal transition to Python."
        :`Python bridge mode active. Step ${episodeStepCount}, score ${episodeScore.toFixed(2)}`;
    document.getElementById("status").textContent=status;

    return {
        state:getState(),
        reward,
        terminated,
        truncated,
        info:{
            score:episodeScore,
            steps:episodeStepCount,
            x:playerCar.x,
            y:playerCar.y,
            speed:playerCar.speed,
            angle:playerCar.angle
        }
    };
}

function resetForPython(){
    resetSimulation();
    return {
        state:getState(),
        info:{
            actionMap:{
                0:"coast",
                1:"accelerate",
                2:"left",
                3:"right",
                4:"accelerate_left",
                5:"accelerate_right",
                6:"brake"
            }
        }
    };
}

function drawScene(){
    carCanvas.height=window.innerHeight;

    carCtx.save();
    carCtx.translate(0,-playerCar.y+carCanvas.height*0.7);

    road.draw(carCtx);
    for(let i=0;i<traffic.length;i++){
        traffic[i].draw(carCtx,"red");
    }
    playerCar.draw(carCtx,"blue",true);

    carCtx.restore();
}

async function maybeRequestPolicyAction(){
    if(!policyMode || !pythonBridge){
        return;
    }
    if(policyFrameCounter % actionRepeatFrames !== 0){
        return;
    }

    const response=await pythonBridge.requestPolicyAction(getState());
    if(response){
        policyAction=response.action;
        latestPolicyInfo=response;
    }
}

function animate(){
    if(policyMode){
        policyFrameCounter++;
        void maybeRequestPolicyAction();
        applyAction(policyAction);
        advanceSimulation();

        const status=latestPolicyInfo
            ?`Policy mode active. Action ${latestPolicyInfo.actionName}`
            :"Policy mode active. Waiting for Python policy server.";
        document.getElementById("status").textContent=status;

        if(playerCar.damaged){
            resetSimulation();
        }
    }else if(!pythonMode){
        advanceSimulation();

        if(playerCar.damaged){
            resetSimulation();
        }
    }

    drawScene();
    requestAnimationFrame(animate);
}
