Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 4 items.

=== ITEM id=9e1ecea8c0acbf27 ===
Gold sentences and facts:
Sentence 0: Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.
  Fact 0.0: Midland F1 Racing was a Formula One constructor.
  Fact 0.1: Midland F1 Racing was a racing team.
  Fact 0.2: Midland F1 Racing is also known as MF1 Racing.
Sentence 1:  In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
  Fact 1.0: In 2007, the team competed as Spyker F1.
  Fact 1.1: In 2008, the team was sold to Indian businessman Vijay Mallya.
  Fact 1.2: In 2008, the team was renamed Force India F1.
Sentence 2: The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.
  Fact 2.0: The Spyker F1 Team was known as the Etihad Aldar Spyker F1 Team for sponsorship reasons.
  Fact 2.1: The Spyker F1 Team was a Formula One team.
  Fact 2.2: The Spyker F1 Team competed in the 2007 Formula One World Championship.
  Fact 2.3: The Spyker F1 Team was created by Spyker Cars after their buyout of the short-lived Midland F1 team.
  Fact 2.4: Midland F1 was formerly known as Jordan Grand Prix.

Retrieved items:
<item 1>
Midland F1 Racing
Midland F1 Racing (also known as MF1 Racing) was a Formula One constructor and racing team.

 It competed in the 2006 Formula One season with drivers Christijan Albers and Tiago Monteiro.

 The team was created by the renaming of Jordan Grand Prix after its purchase by Canadian businessman, and owner of the Midland Group, Alex Shnaider.

 The team was registered as the first Russian Formula One team, reflecting Shnaider's roots, although it continued to be based in the United Kingdom, at
Jordan's Silverstone factory.

 Towards the end of the 2006 season, the team was sold to Spyker Cars N.V.; the team raced in its last three Grands Prix under the official name "Spyker MF1
Racing".

 In 2007, the team competed as Spyker F1, and in 2008 was sold to Indian businessman Vijay Mallya and was renamed Force India F1.
</item 1>

<item 2>
Jaguar R2
The Jaguar R2 was the car with which the Jaguar team competed in the Formula One season.

 It was driven by Eddie Irvine, who was in his second year with the team, and Luciano Burti, who had deputised for Irvine at the 2000 Austrian Grand Prix.

 However, the Brazilian was replaced by Pedro de la Rosa after only four Grands Prix.
</item 2>

<item 3>
1999 British Grand Prix
The 1999 British Grand Prix was a Formula One motor race held on 11 July 1999 at the Silverstone Circuit near Silverstone, England.

 It was the eighth race of the 1999 Formula One season.

 The 60-lap race was won by McLaren driver David Coulthard after he started from third position.

 Eddie Irvine finished second for the Ferrari team and Williams driver Ralf Schumacher came in third.
</item 3>

<item 4>
2001 Monaco Grand Prix
The 2001 Monaco Grand Prix (formally the LIX Grand Prix de Monaco) was a Formula One motor race held at the Circuit de Monaco on 27 May 2001.

 It was the seventh race of the 2001 Formula One season.

 The 78-lap race was won by Michael Schumacher driving for the Ferrari team.

 Rubens Barrichello finished second in the other Ferrari with Eddie Irvine third for the Jaguar team.

 Schumacher's win was his fourth of season, and Irvine's third place was the first podium position for the Jaguar team.
</item 4>

<item 5>
2012–13 Midlands football leagues (levels 9–10)
The 2012–13 Midland Football Alliance season is the 19th in the history of Midland Football Alliance a football competition in England.

 The 2012–13 Midland Football Combination season (known as the 2012–13 Athium Midland Football Combination for sponsorship reasons) is the 76th in the history
of Midland Football Combination a football competition in England and feeder to the Midland Football Alliance.

 The 2012–13 West Midlands (Regional) League season is the 113th in the history of the West Midlands (Regional) League.

 It is also a feeder league to the Midland Football Alliance.
</item 5>

<item 6>
Spyker F8-VII
The Spyker F8-VII (subsequently known as the Force India VJM01) was a Formula One car, constructed by Spyker F1 that competed in the 2007 Formula One World
Championship.

 A "B Specification" car named the Spyker F8-VIIB was launched at the Italian Grand Prix and used for the remainder of the 2007 season.

 The engine of Spyker F8-VII car was Ferrari 056 despite the team opted for 2006-spec engine due to cost reasons.

 For the 2008 World Championship, Force India used a slightly modified version of the F8-VIIB, called the Force India VJM01 named after team owners Vijay
Mallya, Jan Mol and Michiel Mol.

 The VJM01 used 2007-spec Ferrari 056 engines instead of 2008-spec.

 The F8-VII was the only car constructed by Spyker F1 in their own right after their take-over from the struggling Midland F1 team part way through 2006.
</item 6>

<item 7>
Black Country Rangers F.C.
Black Country Rangers Football Club is a football club based in Rowley Regis in the West Midlands.

 They are currently members of the West Midlands (Regional) League Premier Division and play at the Beeches in Cradley, groundsharing with Cradley Town.
</item 7>

<item 8>
Simtek
Simtek (Simulation Technology) was an engineering consultancy firm and Formula One racing team.

 The Formula One (F1) engineering consultancy arm, Simtek Research, was founded in 1989 by Max Mosley and Nick Wirth.

 It originally was involved in many areas of Formula One, including wind tunnel construction and chassis building for third parties.

 Simtek Grand Prix, the racing team, launched in 1993 and competed in the 1994 and 1995 seasons achieving a best result of ninth place.

 With large debts and a lack of sponsorship money, Simtek went into voluntary liquidation in June 1995.
</item 8>

<item 9>
The Triumph Street Triple is a Triumph naked motorcycle introduced in late 2007. Midland F1, formed when Alex Shnaider bought Jordan, raced in 2006 with
Christijan Albers and Tiago Monteiro; sold to Spyker late that year, it became Spyker F1 in 2007, then Force India in 2008. Spyker’s orange-and-silver F8-VII
used Ferrari engines; its updated VJM01 served Force India in 200
</item 9>

<item 10>
F1 2000 (video game)
F1 2000 is a racing video game based on the 2000 Formula One season, developed by EA Sports and released for the PlayStation and Microsoft Windows formats.

 "F1 2000" was the last Visual Sciences F1 racing game to appear on the "PlayStation".

 With an official FIA Formula One license, it includes the full 2000 world championship season, including the new Indianapolis circuit and the Jaguar Racing
team.

 A rival game, "F1 Championship Season 2000", was released on December 23, 2000 for PC, PlayStation, PlayStation 2, Macintosh and Game Boy Color.
</item 10>

<item 11>
1999 Japanese Grand Prix
The 1999 Japanese Grand Prix (formally the XXV Fuji Television Japanese Grand Prix) was a Formula One motor race held on 31 October 1999 at the Suzuka
International Racing Course in Suzuka, Japan.

 It was the sixteenth and final round of the 1999 Formula One season.

 The 53-lap race was won by McLaren driver Mika Häkkinen after starting from second position.

 Michael Schumacher finished second in a Ferrari with team-mate Eddie Irvine finishing third.

 Häkkinen's victory confirmed him as 1999 Drivers' Champion.

 Ferrari were also confirmed as Constructors' Champions.
</item 11>

<item 12>
Jaguar R3
The Jaguar R3 is a Formula One racing car with which Jaguar Racing competed in the 2002 Formula One season.

 The car was launched on January 4, 2002.

 It was driven by Eddie Irvine and Pedro de la Rosa, both retained from 2001.
</item 12>

<item 13>
Speedway Motorsports
Speedway Motorsports, Inc. (SMI) is an American corporation that owns and manages racing facilities that host NASCAR, IndyCar Series, NHRA, World of Outlaws and
other motor racing series.

 The company's headquarters are located at Charlotte Motor Speedway, in the suburbs of Charlotte, NC.

 SMI owns nine racing facilities with a combined seating capacity of approximately 885,000.

 In addition to operating racetracks, SMI owns Performance Racing Network (PRN), U.S. Legends Cars International, and co-owns Motorsports Authentics.
</item 13>

<item 14>
Spyker F1
The Spyker F1 Team, known as the Etihad Aldar Spyker F1 Team for sponsorship reasons was a Formula One team that competed in the 2007 Formula One World
Championship, and was created by Spyker Cars after their buyout of the short-lived Midland F1 (formerly Jordan Grand Prix) team.

 The change to the Spyker name was accompanied by a switch in racing livery from the red and white previously used by Midland, to an orange and silver
scheme—already seen on the Spyker Spyder GT2-R—orange being the national colour and the auto racing colour of the Netherlands.

 At the end of the 2007 season the team was sold and renamed Force India.
</item 14>

<item 15>
Eddie Irvine (born 10 November 1965) is a retired Northern Irish Formula One driver who raced from 1993 to 2002 and finished runner-up in the 1999 championship
with Ferrari. He drove Jordan’s 1994 and 1995 cars alongside Rubens Barrichello, then Jaguar’s R2 in 2001 and R3 in 2002, partnering Luciano Burti and later
Pedro de la Rosa in 2001. The Jordan 194
</item 15>

<item 16>
2005 Chinese Grand Prix
The 2005 Chinese Grand Prix was the final Formula One motor race of the 2005 Formula One season which took place on 16 October 2005 at the Shanghai
International Circuit.

 This was the second Chinese Grand Prix to be held since the event's 2004 inception.

 The race was won by the new World Champion, Renault's Fernando Alonso.

 McLaren driver Kimi Räikkönen was four seconds behind in second position, a reflection of their season long duel for the championship.

 Toyota driver Ralf Schumacher was third.

 Renault won the Constructors' Championship at this race; they had led McLaren by two points before the start of the race.

 This was the final race for Antônio Pizzonia, the Minardi and Jordan teams, although both teams continued into 2006 under different names (Scuderia Toro Rosso
and Midland F1 Racing respectively).

 This was also last win for a car equipped with a 6-speed gearbox and with a V10 engine.
</item 16>

<item 17>
Jordan 194
The Jordan 194 was a Formula One car for the 1994 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 Kelvin Burt was named as test driver, but his mileage in the car was limited.

 The engine was a Hart 1035 3.5 V10, a developed version of the engine which had proved promising in 1993.

 The team's main sponsor was Sasol, with additional financial support coming from Arisco, the Irish government and other smaller sponsors.

 With driver aids such as traction control and active suspension banned for the 1994 season, the car used a conventional semi-automatic gearbox and pushrod
double wishbone suspension.

 The simpler technical regulations of 1994 seemed to benefit Jordan and the 194 recaptured the level of performance seen in the team's debut season, 1991.

 Indeed, the cut-down airbox and drooping front wing of the 194 recalled the design features of the 1991 car.
</item 17>

<item 18>
Marussia F1
The Marussia F1 Team (subsequently Manor Marussia F1 Team) was an Anglo-Russian Formula One racing team and constructor which was based in Banbury, Oxfordshire
in the United Kingdom.

 The team was operated by Manor Motorsport (formerly Marussia Manor Racing), which was previously a subsidiary of Marussia Motors, a now defunct sports car
manufacturer which was based in Moscow.

 The team originally started racing in under the "Virgin Racing" name; the following year Virgin adopted Marussia as a title sponsor becoming "Marussia Virgin
Racing" until being fully rebranded as the "Marussia F1 Team" for .
</item 18>

<item 19>
Jordan 195
The Jordan 195 was a Formula One car for the 1995 season.

 The number 14 seat was taken by Rubens Barrichello and the number 15 seat was taken by Eddie Irvine.

 The team never employed a test driver.

 The engine was a Peugeot A10 3.0 V10.

 The team's main sponsor was Total.
</item 19>

<item 20>
2013–14 Midlands football leagues (levels 9–10)
The 2013–14 Midland Football Alliance season was the 20th and final in the history of Midland Football Alliance, a football competition in England.

 The 2013–14 Midland Football Combination season (known as the 2013–14 Athium Midland Football Combination for sponsorship reasons) was the 77th and final in
the history of Midland Football Combination and it was a feeder to the Midland Football Alliance.

 The 2013–14 West Midlands (Regional) League season was the 114th in the history of the West Midlands (Regional) League.

 It was also a feeder league to the Midland Football Alliance.

 At the end of the season the Midland Alliance and the Midland Combination merged to form the Midland Football League.
</item 20>
=== END ITEM id=9e1ecea8c0acbf27 ===

=== ITEM id=55a7874a31cc0dd0 ===
Gold sentences and facts:
Sentence 0: A transfer case is a part of the drivetrain of four - wheel - drive , all - wheel - drive , and other multiple powered axle vehicles . The transfer case transfers power from the transmission to the front and rear axles by means of drive shafts . It also synchronizes the difference between the rotation of the front and rear wheels , and may contain one or more sets of low range gears for off - road use .
  Fact 0.0: A transfer case is a part of the drivetrain of four-wheel-drive, all-wheel-drive, and other multiple powered axle vehicles.
  Fact 0.1: A transfer case transfers power from the transmission to the front and rear axles by means of drive shafts.
  Fact 0.2: A transfer case synchronizes the difference between the rotation of the front and rear wheels.
  Fact 0.3: A transfer case may contain one or more sets of low range gears for off-road use.

Retrieved items:
<item 1>
Transfer case
Married transfer cases are bolted directly to the transmission , usually between the transmission 's output shaft and the rear or main driveshaft . Sometimes a
married transfer case is an integral part of the transmission and the two components share the same housing or `` case '' , as is commonly found on recent
Subaru products and some other all - wheel - drive cars . Divorced / independent ( edit ) A divorced or independent transfer case is completely separate from
the transmission . It is located further down the driveline than a married transfer case and connected to the transmission output shaft by a short driveshaft .
Independent transfer cases are used on very long wheelbase vehicles , such as commercial trucks or military trucks . Transfer case Shift type ( edit ) M.S.O.F.
( edit ) Manual Shift On - the - Fly transfer cases have a selector lever on the driver 's side floor transmission hump and may also have either two sealed
automatic front axle locking hubs or two manual front axle hub selectors of `` LOCK '' and `` UNLOCK '' or `` FREE '' . To engage the four - wheel - drive
system the vehicle must be moving at a low speed , the speed at which 4x4 can be engaged depends on the vehicle .
</item 1>

<item 2>
Jeep
1958 - 1960 Willys XM443 / M443E1 `` Super Mule '' -- prototypes for 3 ⁄ 4 - ton , underfloor mid-engined platform - trucks , comparable to , but larger than
the M274 `` Mechanical Mule '' 1959 -- 1982 M151 jeep -- Although the M151 was developed and initially produced by Ford , production contracts for the M151A2
were later also awarded to Kaiser Jeep and AM General Corp , a Jeep sister company , once Jeep had become part of AMC . 1970 -- 1982 M151A2 M718A1 Ambulance
M825 Weapons Platform 1960 -- 1968 Jeep M606 1964 US Navy and USMC variants of the Forward Control FC - 170 , labeled `` Truck , Diesel engine , 7000 - pound
GVW , 4x4 '' : M676 Truck , Cargo Pickup M677 Truck , Cargo Pickup w / 4 Dr. Cab M678 Truck , Carry All M679 Truck , Ambulance 1967 -- 1969 Kaiser Jeep M715
truck -- based on the civilian Jeep Gladiator Civilian Jeeps model list This section may be too long and excessively detailed .
</item 2>

<item 3>
Ram Trucks
Pentastar , WGE ) Platforms Transmissions Vehicles Other Big Three Cerberus Capital Management Chrysler Classic Racing Daimler - Chrysler ( 1998 -- 2007 )
History ( Chapter 11 reorganization ) Parent Fiat Chrysler Automobiles Category Dodge Current production Cars Attitude Challenger Charger LX Neon Vision Vans /
SUVs Durango Grand Caravan Journey Trucks ( Ram ) Ram 700 Ram 1200 Ram 1500 / 2500 / 3500 Ram Chassis Cab / Ram Heavy Duty Chassis Cab Discontinued Cars 024 330
400 440 600 880 1500 1800 Alpine Aries Arrow Aspen Attitude Atos Avenger Brisa Caliber Challenger Charger ( B - body ) Charger ( L - body ) Charger Daytona Colt
Colt Vista Conquest Coronet Crusader Custom Custom 880 Custom Royal Custom Royal Lancer D - 500 Dart PF Daytona Deluxe Demon Diplomat Dynasty Fast Four Forza
i10 Intrepid Kingsway La Femme Lancer Lancer Celeste Magnum Matador Mayfair Meadowbrook Mirada Model DU Monaco Neon Neon SRT - 4 Omni Phoenix Polara Regal
Lancer Regent Royal Royal Lancer Savoy SE Shadow Sierra Silver Challenger Spirit St.
</item 3>

<item 4>
Jeep
Off - road abilities Jeep Wrangler off - roading . Jeep advertising has always emphasized the brand 's vehicles ' off - road capabilities . Today , the Wrangler
is one of the few remaining four - wheel - drive vehicles with solid front and rear axles . These axles are known for their durability , strength , and
articulation . New Wranglers come with a Dana 44 rear differential and a Dana 30 front differential . The upgraded Rubicon model of the JK Wrangler is equipped
with electronically activated locking differentials , Dana 44 axles front and rear with 4.10 gears , a 4 : 1 transfer case , electronic sway bar disconnect and
heavy duty suspension . Another benefit of solid axle vehicles is they tend to be easier and cheaper to `` lift '' with aftermarket suspension systems . This
increases the distance between the axle and chassis of the vehicle . By increasing this distance , larger tires can be installed , which will increase the
ground clearance , allowing it to traverse even larger and more difficult obstacles . In addition to higher ground clearance , many owners aim to increase
suspension articulation or `` flex '' to give their Jeeps greatly improved off - road capabilities .
</item 4>

<item 5>
Transfer case
This is necessary because the front and rear tires never turn at the same speed . Different rates of tire rotation are generally due to different tire diameters
( since front and rear tires inevitably wear at different rates ) and different gear ratios in the front and rear differentials since manufacturers will often
have a slightly lower ratio in the front vs. the rear to help with control ( such as a 3.55 : 1 in the rear differential and a 3.54 : 1 in the front
differential ) . If the transfer case did not make up the difference between the two different rates of rotation , binding would occur and the transfer case
could become damaged . This is also why a transfer case that is not designed for on - road use must never be driven on dry pavement . Transfer cases designed
for off - road use can mechanically lock the front and rear axles when needed ( e.g. when one of the axles is on a slippery surfaces or stuck in mud , whereas
the other has better traction ) . This is the equivalent to the differential lock . The transfer case may contain one or more sets of low range gears for off -
road use .
</item 5>

<item 6>
Honda Fit
South Africa Launched in 2003 , it was sold as the Jazz in South Africa . It is available with the 1.3 i - DSI ( badged as a 1.4 ) or 1.5 VTEC engines both
offered with either manual or CVT ( automatic ) transmission . Chile All Honda Fits sold in Chile are built in Brazil , except for a few early 2004 models .
Until 2007 , all three Brazilian trim levels were available LX , LXL and EX , with five - speed manual or CVT automatic transmissions , but for 2008 models ,
the 1.5 - liter 16 - valve VTEC engine is no longer available , while the Brazilian LXL , with 1.35 - liter 8 - valve i - DSI engine , is sold as EX . No
alcohol powered engines are available in Chile . Australia 2004 - 06 Honda Jazz ( Australia ) The Jazz / Fit offering in Australia follows , to a degree , the
Japanese versions ( excluding the 4WD models ) , and was released in Australia in October 2002 .
</item 6>

<item 7>
Transfer case
Those used in sports cars and performance sedans are usually `` transparent '' to the driver ; there is no shifter or select lever . Drive type ( edit ) Gear -
driven ( edit ) There are two different types of internal power - transfer mechanism found in most transfer cases . Gear - driven transfer cases use sets of
gears to drive either the front or both the front and rear driveshafts . These are generally strong , heavy units that are used in large trucks , but there are
currently several gear drive cases in production for passenger cars . Chain - driven ( edit ) Chain - driven transfer cases use a chain to drive most often only
one axle , but can drive both axles . Chain - driven transfer cases are quieter and lighter than gear - driven ones . They are used in vehicles such as compact
trucks , full size trucks , Jeeps and SUVs . Some off - road driving enthusiasts modify their vehicles to use gear - driven transfer cases , accepting the
additional weight and noise to gain the extra strength they generally provide . Housing type ( edit ) Married ( edit ) Transfer cases are also classified as
either `` divorced '' / independent or `` married '' .
</item 7>

<item 8>
Transfer case
1 M.S.O.F. 2.3. 2 E.S.O.F. 3 See also 4 References Functions ( edit ) The transfer case receives power from the transmission and sends it to both the front and
rear axles . This can be done with gears , hydraulics , or chain drive . On some vehicles , such as four - wheel - drive trucks or vehicles intended for off -
road use , this feature is controlled by the driver . The driver can put the transfer case into either `` two - wheel - drive '' or `` four - wheel - drive ''
mode . This is sometimes accomplished by means of a shifter , similar to that in a manual transmission . On some vehicles this may be electronically operated by
a switch instead . Some vehicles , such as all - wheel - drive sports cars , have transfer cases that are not selectable . Such a transfer case is permanently
`` locked '' into all - wheel - drive mode . Transfer cases that are designed to allow for normal road use synchronize the difference between the rotation of
the front and rear wheels , in much the same way the differential acts on a given axle . This is necessary because the front and rear tires never turn at the
same speed .
</item 8>

<item 9>
Transfer case
The transfer case may contain one or more sets of low range gears for off - road use . Low range gears are engaged with a shifter or electronic switch . On many
transfer cases , this shifter is the same as the one that selects 2WD or 4WD operation . Low range gears allow the vehicle to drive at much slower speeds while
still operating within the usable power band / RPM range of the engine . This also increases the torque available at the axles . Low - range gears are used
during slow - speed or extreme off - road maneuvers , such as rockcrawling , navigating dangerous roads , or when pulling a heavy load . This feature is often
absent on all - wheel - drive cars . Some very large vehicles , such as heavy equipment or military trucks , have more than one low - range gear . Types ( edit
) Transfer cases used on `` part - time '' four - wheel - drive off - road vehicles such as trucks , truggies , rock - crawling vehicles , and some military
vehicles generally allow the driver to select 2WD or 4WD , as well as high or low gear ranges .
</item 9>

<item 10>
Honda Fit
All first generation Fit / Jazz models throughout the world utilized the following distinct codes , found in the vehicle 's identification number ( VIN ) : Fit
/ Jazz GD1 : 1.3 L L13A i - DSI Inline - four engine 2WD ( Europe : 1.4 L ) GD2 : 1.3 L L13A i - DSI Inline - four engine 4WD ( Japan only ) GD3 : 1.5 L L15A
VTEC Inline - four engine 2WD GD4 : 1.5 L L15A VTEC Inline - four engine 4WD ( Japan only ) GD5 : 1.2 L L12A Inline - four engine ( Europe ) GE3 : 1.3 L L13A i
- DSI Inline - four engine 2WD ( 2007 Europe 1.4 L model .
</item 10>

<item 11>
Transfer case
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 11>

<item 12>
Firestone Tire and Rubber Company
ATK motorcycles Aurica Motors Autocar Blue Bird Boulder Electric Vehicle Brammo Brunton Stalker Caterpillar FCA US Chrysler Dodge Jeep Ram CNH Industrial Case
CE Case IH Commuter Cars Cushman Cycle - Scoot DeLorean Chenowth Racing Products Eagle Bus Environmental Performance Vehicles Equus Elio Motors Faraday Future
Fisker Inc . Ford Lincoln SVT General Dynamics Land Systems General Motors Buick Cadillac Chevrolet GMC Gillig Glaval Bus GreenTech Harley - Davidson HDT Global
Hennessey HME John Deere Karma Automotive Legacy Local Motors Lockheed Martin Lingenfelter Lenco Industries Mack Trucks Millennium Luxury Coaches Morgan Olson
Mosler Automotive MotoCzysz Motor Coach Industries Myers Motors Navistar International IC Bus International Nissan Commercial Vehicles North American Bus
Industries Oka Oshkosh Pierce Paccar Kenworth Peterbilt Panoz Phoenix Motorcars Polaris Industries Global Electric Motorcars Indian Victory REV Group Champion
Bus Collins ElDorado National E-One Fleetwood Goshen Coach Holiday Rambler Laymor Wheeled Coach Saleen Shelby American SSC North America Starcraft Bus
Superformance Tesla Textron Marine & Land Systems Trans Tech TranStar Racing Ultimaster VIA Motors Visionary Vehicles Wheego Electric Cars ZAP
</item 12>

<item 13>
Jeep
put into production as the Compass 2000 Jeep Commander Concept : Subsequently , put into production as the XK 2000 Jeep Willys 2001 Jeep Willys2 2002 Jeep
Wrangler Tabasco 2002 Jeep Wrangler Patriot : A special decal package for the Wrangler X / Sport 2002 Jeep Wrangler Mountain Biker 2004 Jeep Grand Cherokee ( WJ
) Concierge 2004 Jeep Treo 2004 Jeep Rescue 2004 Jeep Liberator CRD 2005 Jeep Hurricane : The 4 - wheel steering system allows the vehicle to have both a zero
turning circle , and `` crab '' sideways .
</item 13>

<item 14>
Windows Defender
Update Windows Insider WinRE WMI Apps Alarms & Clock Calculator Calendar Camera Character Map Cortana Edge Fax and Scan Feedback Hub Get Help Groove Music
Magnifier Mail Messaging Maps Media Player Movies & TV Mobility Center Money News Narrator Notepad OneDrive OneNote Paint Paint 3D People Phone Companion Photos
Quick Assist Snipping Tool Speech Recognition Skype Sports Sticky Notes View 3D Store Tips Voice Recorder Wallet Weather Windows To Go Windows Story Remix
WordPad Xbox Shell Action Center Aero AutoPlay AutoRun ClearType Explorer Search Indexing Service IFilter Saved search Namespace Special folder Start menu
Taskbar Task View Windows Spotlight Windows XP visual styles Services Service Control Manager BITS CLFS Multimedia Class Scheduler Shadow Copy Task Scheduler
Error Reporting Wireless Zero Configuration File systems CDFS DFS exFAT IFS FAT NTFS Hard link Junction point Mount Point Reparse point Symbolic link TxF EFS
ReFS UDF Server Domains Active Directory DNS Group Policy Roaming user profiles Folder redirection Distributed Transaction Coordinator MSMQ Windows Media
Services Rights Management Services IIS Remote Desktop Services WSUS SharePoint Network Access Protection PWS DFS Replication Remote Differential Compression
Print Services for UNIX Remote Installation Services Windows Deployment Services System Resource Manager Hyper - V Server Core Architecture Architecture of
Windows NT Startup process NT Vista CSRSS Desktop Window
</item 14>

<item 15>
Jeep
Robert Kidder Thomas W. LaSorda Sergio Marchionne Louis Rhodes Places Chrysler Building Chrysler Headquarters and Technology Center Factories Proving grounds
Products Engines ( Hemi , Pentastar , WGE ) Platforms Transmissions Vehicles Other Big Three Cerberus Capital Management Chrysler Classic Racing Daimler -
Chrysler ( 1998 -- 2007 ) History ( Chapter 11 reorganization ) Parent Fiat Chrysler Automobiles Category Fiat Chrysler Automobiles Marques Current Abarth Alfa
Romeo Chrysler Dodge FIAT Fiat Professional Jeep Lancia Maserati Ram Defunct AMC Autobianchi Barreiros Ceirano Commer DeSoto Eagle Fargo Hillman Humber Imperial
Innocenti Karrier Pegaso Plymouth SCAT Seddon Atkinson Singer Simca S.P.A. ( Società Piemontese Automobili ) SRT Sunbeam Valiant Zastava Automobiles
Subsidiaries FCA Italy Subsidiaries Abarth & C .
</item 15>

<item 16>
Electric car
Electrical interference ( edit ) On - board electrical systems generate enough interference that some manufacturers have removed AM radios from their vehicles
due to poor reception . Controls ( edit ) Presently most EV manufacturers do their best to emulate the driving experience as closely as possible to that of a
car with a conventional automatic transmission that motorists in some countries are familiar with . Most models therefore have a PRNDL selector traditionally
found in cars with automatic transmission despite the underlying mechanical differences . Push buttons are the easiest to implement as all modes are implemented
through software on the vehicle 's controller . Even though the motor may be permanently connected to the wheels through a fixed - ratio gear and no parking
pawl may be present the modes `` P '' and `` N '' will still be provided on the selector . In this case the motor is disabled in `` N '' and an electrically
actuated hand brake provides the `` P '' mode . In some cars the motor will spin slowly to provide a small amount of creep in `` D '' , similar to a traditional
automatic . When the foot is lifted from the accelerator of an ICE , engine braking causes the car to slow .
</item 16>

<item 17>
Transfer case
Transfer case - wikipedia Transfer case Jump to : navigation , search For the US military use of the term , see coffin . Inside of a 231 New Process Gear
transfer case . Part - time / Manual , shift on the fly A transfer case is a part of the drivetrain of four - wheel - drive , all - wheel - drive , and other
multiple powered axle vehicles . The transfer case transfers power from the transmission to the front and rear axles by means of drive shafts . It also
synchronizes the difference between the rotation of the front and rear wheels , and may contain one or more sets of low range gears for off - road use .
Contents ( hide ) 1 Functions 2 Types 2.1 Drive type 2.1. 1 Gear - driven 2.1. 2 Chain - driven 2.2 Housing type 2.2. 1 Married 2.2. 2 Divorced / independent
2.3 Transfer case shift type 2.3. 1 M.S.O.F. 2.3. 2 E.S.O.F.
</item 17>

<item 18>
Jeep
0 5 6 7 8 9 0 5 6 7 8 9 0 5 6 7 8 Traditional CJ - 5 CJ - 7 Wrangler ( YJ ) Wrangler ( TJ ) Wrangler ( JK ) Wrangler ( JL ) Wrangler Unlimited ( LJ ) Wrangler
Unlimited ( JKU ) Wrangler Unlimited ( JLU ) Subcompact crossover Renegade ( BU ) Compact crossover Compass ( MK49 ) Compass ( MP ) Patriot ( MK74 ) Mid-size
crossover Cherokee ( KL ) Compact SUV Cherokee / Wagoneer ( XJ ) Liberty / Cherokee ( KJ ) Liberty / Cherokee ( KK ) Mid-size SUV Grand Cherokee / Grand
Wagoneer ( ZJ ) Grand Cherokee ( WJ ) Grand Cherokee ( WK ) Grand Cherokee ( WK2 ) Commander ( XK ) Full - size SUV Cherokee ( SJ ) Wagoneer / Grand Wagoneer (
SJ ) Compact pickup CJ - 8 ( Scrambler ) Comanche ( MJ ) Midsize pickup CJ - 10 Scrambler ( JT ) Full - size pickup J - Series FCA US LLC Marques Current
Chrysler Dodge Jeep Ram Fiat Automobiles ( USA ) Defunct AMC ( 1966
</item 18>

<item 19>
Transfer case
This is only for the four - wheel - drive high setting . To engage the four - wheel - drive low setting , the vehicle must be stopped and the transmission must
be shifted to neutral , then the four - wheel - drive low can be selected . ESOF ( edit ) Electronic Shift On - the - Fly ( ESOF ) transfer cases have a dash -
mounted selector switch or buttons with front sealed automatic locking axle hubs or drive flanges . Some vehicles , such as Jeeps , also have what is called
SelecTrac , which has a slider switch on the center console . Unlike the manual transfer case , this system has a transfer case motor . To engage the four -
wheel - drive system the vehicle must be moving at a lower speeds , the speed at which 4x4 can be engaged depends on the vehicle . This is only for the four -
wheel - drive high setting . To engage the four - wheel - drive low setting , the vehicle must be stopped and the transmission must be shifted to neutral , then
the four - wheel - drive low can be selected .
</item 19>

<item 20>
Transfer case
See also ( edit ) NP - 205 AMC / Jeep Transmissions Jeep four wheel drive systems Mitsubishi Super Select References ( edit ) Jump up ^
http://www.cdxetextbook.com/trans/finalDrives/allWheel/transfercasediff.html Transfer case differential action Jump up ^
http://www.fourwheeler.com/techarticles/68958_how_transfer_cases_work/index.html How Transfer Cases Work Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Transfer_case&oldid=805616544 '' Categories : Vehicle technology Four - wheel drive layout Hidden categories : All
articles with unsourced statements Articles with unsourced statements from May 2015 Articles with unsourced statements from March 2012 Talk Contents About
Wikipedia فارسی 日本 語 Polski Русский Simple English Svenska Українська Edit links This page was last edited on 16 October 2017 , at 15 : 12 . Text is available
under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy
.
</item 20>
=== END ITEM id=55a7874a31cc0dd0 ===

=== ITEM id=1fa872dee32a7ee5 ===
Gold sentences and facts:
Sentence 0: Mirpur University of Science & Technology (میرپور یونیورسٹی براۓ سائنس اور ٹیکنولوجی) (MUST) was formerly a constituent college of University of Azad Jammu and Kashmir as University College of Engineering & Technology Mirpur (UCET Mirpur).
  Fact 0.0: Mirpur University of Science & Technology (MUST) was formerly a constituent college of University of Azad Jammu and Kashmir.
  Fact 0.1: The Urdu name of Mirpur University of Science & Technology is میرپور یونیورسٹی براۓ سائنس اور ٹیکنولوجی.
  Fact 0.2: Mirpur University of Science & Technology was formerly named University College of Engineering & Technology Mirpur (UCET Mirpur).
Sentence 1: The University of Debrecen (Hungarian: "Debreceni Egyetem" ) is a university located in Debrecen, Hungary.
  Fact 1.0: The University of Debrecen is a university located in Debrecen, Hungary.
  Fact 1.1: The Hungarian name of the University of Debrecen is 'Debreceni Egyetem'.

Retrieved items:
<item 1>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 1>

<item 2>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 2>

<item 3>
Béla Bartók Music High School
Béla Bartók Music High School (Bartók Béla Zeneművészeti Szakközépiskola) is situated in the Palace of Music (Zenepalota) in Bartók square Miskolc, Hungary.

It is a famous Music school named after the famous Hungarian composer Béla Bartók.

It was founded in 1966.
</item 3>

<item 4>
Ural Federal University
The Ural Federal University named after the first President of Russia B. N. Yeltsin (Russian: Уральский федеральный университет имени первого Президента России
Б.Н.

 Ельцина, "Uralʹskiĭ federalʹnyĭ universitet imeni pervogo Prezidenta Rossii B.N. Yelʹtsina", often shortened to UrFU, УрФУ ) (formed by a merger of the Ural
State Technical University and Ural State University) is one of the leading educational institutions in the Ural region.

 Ural Federal University acts as a research and innovation center of the Ural region and has close cooperation with the Russian Academy of Sciences.

 Training of students is carried out in four main areas of knowledge and 108 academic majors.

 The links between the university and intermediate educational institutions are actively developed.
</item 4>

<item 5>
Mirpur University of Science and Technology
Mirpur University of Science & Technology (میرپور یونیورسٹی براۓ سائنس اور ٹیکنولوجی) (MUST) was formerly a constituent college of University of Azad Jammu and
Kashmir as University College of Engineering & Technology Mirpur (UCET Mirpur).

 It is a state university and the President of Azad Jammu & Kashmir is the Chancellor of the university.

 The Vice-Chancellor is the executive head and manages the university functions.
</item 5>

<item 6>
Education in Hyderabad
Hyderabad is an important seat of learning in southern India.

 The city hosts two central universities, three deemed universities, and six state universities.

 Osmania University is one of the oldest universities in India.

 Many institutes for education like University of Hyderabad, Jawaharlal Nehru Technological University, Hyderabad, International Institute of Information
Technology, Indian Institute of Technology, Hyderabad, Tata Institute of Fundamental Research,Hyderabad, Icfai University, Birla Institute of Technology and
Science, Pilani – Hyderabad and medical colleges like Nizam's Institute of Medical Sciences are located there.

 Also based in the city are the Institute of Public Enterprise and the National Academy of Legal Studies & Research (NALSAR).

 Hyderabad has various research institutes such as the Indian Institute of Chemical Technology, Centre for Cellular and Molecular Biology.

 It is also the home of Maulana Azad National Urdu University as well as Dr. B.R. Ambedkar Open University.

 This educational infrastructure attracts students from all over India and some international students (especially from Africa and the Middle East).

 Most prolific business school in India Nmims is also expanding its roots in Hyderabad.
</item 6>

<item 7>
Commonwealth System of Higher Education
The Commonwealth System of Higher Education is a statutory designation by the Commonwealth of Pennsylvania that confers "state-related" status on four
universities located within the state.

 The designation establishes the schools as an "instrumentality of the commonwealth" and provides each university with annual, non-preferred financial
appropriations in exchange offering tuition discounts to students that are residents of Pennsylvania and a minority state-representation on each school's board
of trustees.

 Legally, however, the universities remain separate and private entities, operating under their own charters, governed by independent boards of trustees, and
with its assets under their own ownership and control thereby retaining much of the freedom and individuality of private institutions, both administratively and
academically.

 It is the only public-private hybrid system of higher education in the United States that is so construed, although Cornell University, the University of
Delaware, and Rutgers University represent alternative types of public-private university hybrids.
</item 7>

<item 8>
Polytech'Paris-UPMC
Within the French University "Pierre et Marie Curie" (Paris VI) there is an engineering school offering courses backed by research laboratories and leading to a
state-recognised degree.

 The Polytech'Paris-UPMC is a member of the Polytech' Network, which is a network of 11 graduate engineering schools within France's leading science
universities located in Marseille, Nantes, Montpellier, Nice, Grenoble, Paris, Chambéry, Clermont-Ferrand, Orléans, Tours and Lille.
</item 8>

<item 9>
University of Delaware Botanic Gardens
The University of Delaware Botanic Gardens are botanical gardens and an arboretum located on the campus of the University of Delaware, in Newark, Delaware,
United States.

 The gardens are open to the public without charge.
</item 9>

<item 10>
Lydia Patterson Institute
Lydia Patterson Institute is a Methodist Christian college-preparatory school located in El Paso, Texas, United States.

 Founded in 1913, it offers programs for Spanish-speaking children, primarily from Juarez, to attend high school in the United States and attend an American
undergraduate university.

 All high school classes are taught in English, and the school is accredited by the Southern Association of Colleges and Schools.
</item 10>

<item 11>
Bangladesh University of Business and Technology
Bangladesh University of Business and Technology (Bengali: বাংলাদেশ ইউনিভার্সিটি অফ বিজনেস অ্যান্ড টেকনোলজি ) or BUBT is one of the eight private universities
to receive the green Signal from the government, located in Mirpur, Dhaka, Bangladesh.

 The university was established under the Private University Act 1992.

 BUBT is regulated by the Bangladesh University Grants Commission (UGC).
</item 11>

<item 12>
Albanian University in Berat
Through presentations, research and exchange, the University directs and encourages the identification and development of projects that will once again
consolidate its primary purpose, scientific development, and research toward better quality.
</item 12>

<item 13>
University of Debrecen
The University of Debrecen (Hungarian: "Debreceni Egyetem" ) is a university located in Debrecen, Hungary.

 It is the oldest continuously operating institution of higher education in Hungary (since 1538).

 The university has a well established programme in the English language for international students, particularly in the Medical field, which first established
education in English in 1986.

 There are nearly 4000 international students studying at the university.
</item 13>

<item 14>
Lake Fehér (Szeged)
Lake Fehér is a lake of Hungary.

 It is named Fehér (White), because it is white.

 It is a part of Kiskunság National Park, and it is situated just north of the town of Szeged.

 It covers an area of 14 square kilometres.

 Lake Fehér is Hungary's largest saltwater lake.

 It is carefully protected because it is home to 280 species of bird and because of its ancient flora.

 The area is an important stop in the migration of European birds, and serves as a resting and feeding place for them.

 During the migration season, crowds of cranes, wild geese, and teal varieties are visible on Lake Fehér.
</item 14>

<item 15>
Palace of Music (Miskolc)
The Palace of Music ("Zenepalota") is a building in Bartók square, Miskolc, Hungary.

 It is the building of the Béla Bartók Secondary School and the Béla Bartók Music Institute (a faculty of the University of Miskolc.)

 The Palace was designed by Gyula Waelder in Neo-baroque style and was built between 1926 and 1927.

 The construction was financed from USA loans, just like that of the Hotel Palace in Lillafüred and the Market Hall on Búza tér.
</item 15>

<item 16>
Gene Mako
His father, Bartholomew Mako (Hungarian: "Makó Bertalan" ), graduated from the Budapest Academy of Fine Arts in 1914.

 He started to work as a draftsman for his mentor Viktor Madarász.

 He was an avid soccer player himself.

 He fought in World War I.

 After the war, he left Hungary with his wife, Georgina Elizabeth Farkas Mako (Hungarian: "Makó Farkas Erzsébet Georgina" ) and only son, traveling first to
Italy, then stopping for three years in Buenos Aires, Argentina, before settling in Los Angeles, California.

 There he created works for public places like churches, libraries and post offices.

 Gene attended to the Glendale High School and the University of Southern California although he was offered a Hungarian University Scholarship in the meantime.

 He quit before graduation.
</item 16>

<item 17>
Presbyterian University College
The Presbyterian University College, Ghana is a partially private & public university located at Abetifi-Kwahu in the Eastern Region of Ghana.

 It is one of the new universities in Ghana granted accreditation by the National Accreditation Board.

 It was established by the Presbyterian Church of Ghana on 23 November 2003 and inaugurated on 27 March 2004 by the president of Ghana, John Agyekum Kufuor.
</item 17>

<item 18>
Ural Federal University
The links between the university and intermediate educational institutions are actively developed.

 The University also performs consistent work on establishing strategic partnership with employers for the sake of development of the regional economy:
employers are involved in the educational environment as direct participants, large-scale enployers-sponsored and corporate education is carried out based on
the client-centered approach, joint business projects in economic and social areas are realized.
</item 18>

<item 19>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 19>

<item 20>
Albanian University in Berat
The University of Berat is a private institution, independent and secular Higher Education, which operates the state fee.

 Licensed by the Council of Ministers, no. 697 dated 18.06.2009, he opened the doors in the academic year 2009- 2010, offering programs in two faculties:
Faculty of Social Sciences Programs in Science Teaching Legal, Political Science and Psychology General Administration and the Faculty of Economics with
Learning programs in Banking and Finance-Business Administration.

 During the first academic year, about 1,000 students attended studies.

 A year later, this new institution offering undergraduate degrees in study programs: Preschool Teacher Education, Primary Education Teacher, English Language,
Nursing, Engineering Computer and Information Technology, thus finalizing the 2010-2011 academic year with the opening of two new faculties: Faculty of Medical
Sciences and the Faculty of Architecture and Inxhinierive.

 Academic Year 2010-2011 finds the University Berat with about 2600 students in the first cycle of study.

 Since the first year of its inception, the institution pointed at the center of academic life, the promotion of intellectual product and melting learning and
research.
</item 20>
=== END ITEM id=1fa872dee32a7ee5 ===

=== ITEM id=a5cf9b2d1c099b39 ===
Gold sentences and facts:
Sentence 0: Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
  Fact 0.0: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 0.1: Nooksack Falls is in the North Cascades range of Washington
  Fact 0.2: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 0.3: Deer hunting scenes are associated with Nooksack Falls
Sentence 1: St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok , Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes . Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
  Fact 1.0: St. Theodosius Russian Orthodox Cathedral is in the Tremont neighborhood of Cleveland, Ohio
  Fact 1.1: The name plaque of St. Theodosius Russian Orthodox Cathedral is clearly visible in one scene
  Fact 1.2: Lemko Hall is in Cleveland, Ohio
  Fact 1.3: Lemko Hall is also located in Tremont
  Fact 1.4: The wedding banquet was filmed at Lemko Hall
  Fact 1.5: The name of Lemko Hall is clearly visible in one scene
  Fact 1.6: U.S. Steel Central Furnaces are in Cleveland, Ohio
  Fact 1.7: Opening sequence steel mill scenes are at U.S. Steel Central Furnaces
  Fact 1.8: Patpong, Bangkok, Thailand is the area used to represent Saigon's red light district
  Fact 1.9: Sai Yok is a location in Kanchanaburi Province, Thailand
  Fact 1.10: Mount Baker-Snoqualmie National Forest is in the North Cascades range of Washington
  Fact 1.11: Nooksack Falls is in the North Cascades range of Washington
  Fact 1.12: Deer hunting scenes are associated with Mount Baker-Snoqualmie National Forest
  Fact 1.13: Deer hunting scenes are associated with Nooksack Falls
  Fact 1.14: Steubenville, Ohio is a location used for some mill and neighborhood shots
  Fact 1.15: Struthers, Ohio is a location used for external house and long-range road shots
  Fact 1.16: The town's bowling alley is the Bowladrome Lanes
  Fact 1.17: The Bowladrome Lanes are located at 56 State Street, Struthers, Ohio
  Fact 1.18: Weirton, West Virginia is a location used for mill and trailer shots
  Fact 1.19: River Kwai, Thailand is the location of the prison camp and initial Russian roulette scene

Retrieved items:
<item 1>
The Deer Hunter
The Deer Hunter - wikipedia The Deer Hunter Jump to : navigation , search For other uses , see Deer Hunter ( disambiguation ) . The Deer Hunter UK theatrical
release poster Directed by Michael Cimino Produced by Barry Spikings Michael Deeley Michael Cimino John Peverall Screenplay by Deric Washburn Story by Deric
Washburn Michael Cimino Louis Garfinkle Quinn K. Redeker Starring Robert De Niro John Cazale John Savage Meryl Streep Christopher Walken Music by Stanley Myers
Cinematography Vilmos Zsigmond Edited by Peter Zinner Production company EMI Distributed by Universal Pictures Release date December 8 , 1978 ( 1978 - 12 - 08 )
( Los Angeles ) February 23 , 1979 ( 1979 - 02 - 23 ) ( United States ) Running time 183 minutes Country United States Language English Russian Vietnamese
French Budget $15 million Box office $49 million The Deer Hunter is a 1978 American epic war drama film co-written and directed by Michael Cimino about a trio
of Russian American steelworkers whose lives are changed forever after they fight in the Vietnam War .
</item 1>

<item 2>
The Deer Hunter
Additionally , director Cimino instructed the props department to fashion complete Pennsylvania IDs for each of them , including driver 's licenses , medical
cards , and various other pieces of paraphernalia , in order to enhance each actor 's sense of his character . Pre-production ( edit ) There has been
considerable debate , controversy , and conflicting stories about how The Deer Hunter was initially developed and written . Director and co-writer Michael
Cimino , writer Deric Washburn , and producers Barry Spikings and Michael Deeley all have different versions of how the film came to be . Development ( edit )
In 1968 , the record company EMI formed a new company called EMI Films , headed by producers Barry Spikings and Michael Deeley . Deeley purchased the first
draft of a spec script called The Man Who Came to Play , written by Louis Garfinkle and Quinn K. Redeker , for $19,000 . The spec script was about people who go
to Las Vegas to play Russian roulette . `` The screenplay had struck me as brilliant , '' wrote Deeley , `` but it was n't complete .
</item 2>

<item 3>
The Deer Hunter
In the end , it took 51 minutes . Deeley believes that Cimino always planned to make this prologue last for an hour , and `` the plan was to be advanced by
stealth rather than straight dealing . '' At this point in the production , nearly halfway through principal photography , Cimino was already over budget , and
producer Spikings could tell from the script that shooting the extended scene could sink the project . The bar and the steel mill ( edit ) The bar was specially
constructed in an empty storefront in Mingo Junction , Ohio for $25,000 ; it later became an actual saloon for local steel mill workers . U.S. Steel allowed
filming inside its Cleveland mill , including placing the actors around the furnace floor , only after securing a $5 million insurance policy . Other filming
took place in Pittsburgh . Hunting the Deer ( edit ) The first deer to be shot was depicted in a `` gruesome close - up '' , although he was hit with a
tranquilizer dart . The stag that Michael allows to get away later was the same one used on TV commercials for the Connecticut Life Insurance Company .
</item 3>

<item 4>
The Deer Hunter
I 'd been working 20 hours a day for a month . I got on the plane the next day , and I went back to Manhattan and my carpenter job . '' Deeley 's reaction to
the revised script ( edit ) Deeley felt the revised script , now called The Deer Hunter , broke fresh ground for the project . The protagonist in the Redeker /
Garfinkle script , Merle , was an individual who sustained a bad injury in active service and was damaged psychologically by his violent experiences , but was
nevertheless a tough character with strong nerves and guts . Cimino and Washburn 's revised script distilled the three aspects of Merle 's personality and
separated them out into three distinct characters . They became three old friends who grew up in the same small industrial town and worked in the same steel
mill , and in due course were drafted together to Vietnam . In the original script , the roles of Merle ( later renamed Mike ) and Nick were reversed in the
last half of the film . Nick returns home to Linda , while Mike remains in Vietnam , sends money home to help Steven , and meets his tragic fate at the Russian
roulette table .
</item 4>

<item 5>
The Deer Hunter
His direction to his actors : `` You put the gun to your head , Chris , you shoot , you fall over and Bobby cradles your head . '' Filming locations ( edit )
Lemko Hall St. Theodosius Russian Orthodox Cathedral , in the Tremont neighborhood of Cleveland , Ohio . The name plaque is clearly visible in one scene . Lemko
Hall , Cleveland , Ohio . Also located in Tremont , the wedding banquet was filmed here . The name is clearly visible in one scene . U.S. Steel Central Furnaces
in Cleveland , Ohio . Opening sequence steel mill scenes . Patpong , Bangkok , Thailand , the area used to represent Saigon 's red light district . Sai Yok ,
Kanchanaburi Province , Thailand Mount Baker - Snoqualmie National Forest and Nooksack Falls in the North Cascades range of , Washington , deer hunting scenes .
Steubenville , Ohio , for some mill and neighborhood shots . Struthers , Ohio , for external house and long - range road shots .
</item 5>

<item 6>
The Deer Hunter
2 Washburn 's claim 3.2. 3 Deeley 's reaction to the revised script 4 Filming 4.1 The wedding scenes 4.2 The bar and the steel mill 4.3 Hunting the deer 4.4
Vietnam and the Russian roulette scenes 4.5 Filming locations 5 Post-production 5.1 Sound design 5.2 Previews 6 Soundtrack 6.1 Selected tracks 7 Release 8
Analysis 8.1 Controversy over Russian roulette 8.1. 1 Critics ' response 8.1.
</item 6>

<item 7>
The Deer Hunter
During the helicopter stunt , the runners caught on the rope bridge as the helicopter rose , it threatened to seriously injure De Niro and Savage . The actors
gestured and yelled furiously to the crew in the helicopter to warn them . Footage of this is included in the film . According to Cimino , De Niro requested a
live cartridge in the revolver for the scene in which he subjects John Cazale 's character to an impromptu game of Russian roulette , to heighten the intensity
of the situation . Cazale agreed without protest , but obsessively rechecked the gun before each take to make sure that the live round was n't next in the
chamber . While appearing later in the film , the first scenes shot upon arrival in Thailand were the hospital sequences between Walken and the military doctor
. Deeley believed that this scene was `` the spur that would earn him an Academy Award . '' In the final scene in the gambling den between Mike and Nick ,
Cimino had Walken and De Niro improvise in one take .
</item 7>

<item 8>
The Deer Hunter
The reception scene was filmed at nearby Lemko Hall . The amateur extras lined up for the crowded wedding - dance sequences drank real liquor and beer . The
scenes were filmed in the summer , but were set in the fall . To accomplish a look of fall , individual leaves were removed from deciduous trees . Zsigmond also
had to desaturate the colors of the exterior shots , partly in camera and in the laboratory processing . The production manager asked each of the Russian
immigrant extras to bring to the location a gift - wrapped box to double for wedding presents . The manager figured if the extras did this , not only would the
production save time and money , but the gifts would also look more authentic . Once the unit wrapped and the extras disappeared , the crew discovered to their
amusement that the boxes were n't empty but filled with real presents , from china to silverware . `` Who got to keep all these wonderful offerings , '' wrote
Deeley `` is a mystery I never quite fathomed . '' Cimino originally claimed that the wedding scene would take up 21 minutes of screen time . In the end , it
took 51 minutes .
</item 8>

<item 9>
The Deer Hunter
Struthers , Ohio , for external house and long - range road shots . Also including , the town 's bowling alley is the Bowladrome Lanes , located at 56 State
Street , Struthers , Ohio . Weirton , West Virginia , for mill and trailer shots . River Kwai , Thailand , Prison camp and initial Russian roulette scene .
Post-production ( edit ) By this point , The Deer Hunter had cost $13 million and the film still had to go through an arduous post-production . Film editor
Peter Zinner was given 600,000 feet of printed film to edit , a monumental task at the time . Producers Spikings and Deeley were pleased with the first cut ,
which ran for three and a half hours . `` We were thrilled by what we saw , '' wrote Deeley , `` and knew that within the three and a half hours we watched
there was a riveting film . '' Executives from Universal , including Lew Wasserman and Sid Sheinberg , were not very enthusiastic . `` I think they were shocked
, '' recalled Spikings . `` What really upset them was ' God Bless America ' .
</item 9>

<item 10>
The Deer Hunter
( Television Production ) . Chicago , IL : WTTW . ^ Jump up to : The Deer Hunter ( 1978 ) -- Filming locations Jump up ^ `` Lemko Hall '' . The Encyclopedia of
Cleveland History . May 24 , 2002 . Jump up ^ `` 7 Movie Locations in Bangkok - Bangkok.com Magazine '' . Bangkok.com . Retrieved 2016 - 10 - 17 . Jump up ^ Nam
, Suzanne ( 2012 ) . Moon Thailand . Avalon Travel . p. 320 . ISBN 9781598809695 . Jump up ^ Krause , Mariella ( 2013 ) . Lonely Planet Pacific Northwest 's
Best Trips . Lonely Planet . p. 118 . ISBN 1741798159 . Jump up ^ `` The Deer Hunter film locations ( 1978 ) '' . Movie-locations.com . Retrieved 2016 - 10 - 17
. Jump up ^ Randy Fox Writer and photographer ( 2012 - 05 - 05 ) .
</item 10>
=== END ITEM id=a5cf9b2d1c099b39 ===
