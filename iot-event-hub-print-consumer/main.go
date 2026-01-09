package main

import (
	"context"
	"log"
	"sync"

	"github.com/Azure/azure-sdk-for-go/sdk/messaging/azeventhubs"
)

// main continuously reads events coming through the event hub and then simply prints them out.
func main() {
	// https://portal.azure.com/#@guohouzuohotmail.onmicrosoft.com/resource/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourceGroups/hzgl-lora-communicator-iot/providers/Microsoft.EventHub/namespaces/evhubns-q7uk544x7yrn6/eventhubs/iot-sensing-telemetry/saskey
	// Event hub instance: iot-sensing-telemetry
	// Shared access policy: iot-sensing-telemetry
	connectionString := "Endpoint=sb://evhubns-q7uk544x7yrn6.servicebus.windows.net/;SharedAccessKeyName=all-powerful-client;SharedAccessKey=;EntityPath=iot-sensing-telemetry"
	// https://portal.azure.com/#@guohouzuohotmail.onmicrosoft.com/resource/subscriptions/16c60a18-5443-433e-b7e8-09014f08e639/resourceGroups/hzgl-lora-communicator-iot/providers/Microsoft.EventHub/namespaces/evhubns-q7uk544x7yrn6/eventhubs/iot-sensing-telemetry/consumergroups
	consumerGroup := "iot-hub-event-reader"
	consumerClient, err := azeventhubs.NewConsumerClientFromConnectionString(connectionString, "", consumerGroup, nil)

	if err != nil {
		log.Panic(err)
	}

	log.Print("getting hub properties")
	properties, err := consumerClient.GetEventHubProperties(context.Background(), nil)
	if err != nil {
		log.Panic(err)
	}
	log.Printf("hub properties: %+v", properties)

	partClients := make([]*azeventhubs.PartitionClient, 0)
	for _, partitionID := range properties.PartitionIDs {
		partClient, err := consumerClient.NewPartitionClient(partitionID, nil)
		if err != nil {
			log.Panic(err)
		}
		partClients = append(partClients, partClient)
	}

	wg := new(sync.WaitGroup)
	wg.Add(len(partClients))
	for _, client := range partClients {
		go func(client *azeventhubs.PartitionClient) {
			defer wg.Done()
			for {
				received, err := client.ReceiveEvents(context.Background(), 1, nil)
				if err != nil {
					log.Printf("partition client err: %v", err)
					return
				}
				for _, ev := range received {
					log.Printf("Received event: %+v %q %+v", ev.EnqueuedTime, *ev.ContentType, string(ev.Body))
				}
			}

		}(client)
	}
	wg.Wait()
}
