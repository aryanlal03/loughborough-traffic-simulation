+=============================================================+
                           READ ME
+=============================================================+
Hello, I am adding this file to just run through a couple of important details and answer any questions you might have regarding the submission.

You might notice that a bunch of xml files pop up when running the .sumocfg file. These files are name e1_1.xml, e1_2.xml, etc. These files are generated every time the sumocfg is run to create lane detectors that allow for actuated traffic lights - which were required for me to reduce some of the congestion caused in sumo GUI due to janky network generation.

Another important detail to note is that the consolidate_excel_file_data.py script will not run as expected without all of the csv files from the dft.gov.uk website. I am not adding all of these csv files to lower the amount of material involved in the submission folder.

To reduce the amount of lines in one script I have also split the visualisation and model training code into separate scripts. To run data_visualiser.py, please run the main function in the traffic_demand_generator.py as it calls the data visualiser.

I have also added all my code reference material at the bottom of each python file.

That is all I wanted to mention, thank you for reading and hopefully you won't find the report too boring of a read!