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

=== ITEM id=aed10d3b356680f9 ===
Gold sentences and facts:
Sentence 0: Prior to 1940 the term `` jeep '' had been used as U.S. Army slang for new recruits or vehicles , but the World War II `` jeep '' that went into production in 1941 specifically tied the name to this light military 4x4 , arguably making them the oldest four - wheel drive mass - production vehicles now known as SUVs . The Jeep became the primary light 4 - wheel - drive vehicle of the United States Army and the Allies during World War II , as well as the postwar period . The term became common worldwide in the wake of the war . Doug Stewart noted : `` The spartan , cramped , and unstintingly functional jeep became the ubiquitous World War II four - wheeled personification of Yankee ingenuity and cocky , can - do determination . ''
  Fact 0.0: Before 1940, 'jeep' had been used as U.S. Army slang for new recruits or vehicles
  Fact 0.1: The World War II 'jeep' that went into production in 1941 specifically tied the name to a light military 4x4
  Fact 0.2: The World War II jeep arguably made these vehicles the oldest four-wheel drive mass-production vehicles now known as SUVs
  Fact 0.3: The Jeep became the primary light four-wheel-drive vehicle of the United States Army during World War II
  Fact 0.4: The Jeep became the primary light four-wheel-drive vehicle of the Allies during World War II
  Fact 0.5: The Jeep was the primary light four-wheel-drive vehicle of the United States Army and the Allies in the postwar period
  Fact 0.6: The term 'jeep' became common worldwide in the wake of the war
  Fact 0.7: Doug Stewart noted that the spartan, cramped, and unstintingly functional jeep became the ubiquitous World War II four-wheeled personification of Yankee ingenuity and cocky, can-do determination
Sentence 1: At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are suitable for use on rough terrain .
  Fact 1.0: At least two Jeep models, the CJ-5 and the SJ Wagoneer, enjoyed extraordinary three-decade production runs
  Fact 1.1: The CJ-5 and the SJ Wagoneer each had a production run of a single body generation
  Fact 1.2: Jeeps have inspired a number of other light utility vehicles since the war, such as the Land Rover
  Fact 1.3: Many Jeep variants serving similar military and civilian roles have since been designed in other nations
  Fact 1.4: In lowercase, the term 'jeep' continues to be used as a generic term
  Fact 1.5: The generic term 'jeep' refers to vehicles inspired by the Jeep that are suitable for use on rough terrain
Sentence 2: Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep 's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in 2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone , over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth between $22 and $33.5 billion -- slightly more than all of FCA ( US ) .
  Fact 2.0: Jeep's current product range consists solely of sport utility vehicles and off-road vehicles
  Fact 2.1: Jeep's product range has also included pickup trucks in the past
  Fact 2.2: Some of Jeep's vehicles, such as the Grand Cherokee and the Wagoneer, reach into the luxury segment
  Fact 2.3: Jeep sold 1.4 million SUVs globally in 2016
  Fact 2.4: Jeep sold 500,000 SUVs globally in 2008
  Fact 2.5: Two-thirds of the 1.4 million SUVs Jeep sold globally in 2016 were sold in North America
  Fact 2.6: Jeep was Fiat-Chrysler's best selling brand in the U.S. during the first half of 2017
  Fact 2.7: In the U.S. alone, over 2400 dealerships hold franchise rights to sell Jeep-branded vehicles
  Fact 2.8: If Jeep were spun off into a separate company, it is estimated to be worth between $22 and $33.5 billion
  Fact 2.9: That estimated value is slightly more than all of FCA (US)

Retrieved items:
<item 1>
Jeep
( prototype ) 1963 Jeep XM - 200 : J200 based concept for developing a low - cost vehicle for third - world countries 1965 Jeep / Renault Model H : A light 4x4
prototype based on the Renault 16 1966 FWD Concept Jeepvair : Similar to the Model H but with a Chevrolet Corvair powertrain 1970 XJ001 1970 XJ002 1971 Jeep
Cowboy : A design study using AMC 's `` compact '' automobile platform 1977 Jeep II 1979 Jeep Jeepster II 1986 Cherokee Targa : A two - door Cherokee
convertible ( later revised as Jeep Freedom show car ) 1987 Comanche Thunderchief : This vehicle was put into production later as the Comanche Eliminator 1989
Jeep Concept 1 : Evolved into the ZJ Grand Cherokee 1989 Jeep Rubicon Wrangler : This vehicle was later put in production 1990 Jeep JJ : Essentially what would
later be called the Icon 1990 Jeep Freedom : A revised Cherokee Targa 1991 Jeep Wagoneer 2000 : A large design concept 1993 Jeep Ecco 1997 Jeep Cherokee
Casablanca : A special edition of Cherokee ,
</item 1>

<item 2>
Jeep
and `` crab '' sideways . Its engine was later put in the Grand Cherokee ( WK ) SRT - 8 2005 Jeep Gladiator Concept 2005 Jeep Aggressor ( the Rezo ) 2007 Jeep
Trailhawk 2008 Jeep Renegade 2010 Jeep J8 2010 Jeep Nukizer : Design study inspired by the Military Kaiser M - 715 2011 Jeep Wrangler Pork Chop 2011 Jeep
Compass Canyon : uses a 2 1 / 8 inch lift 2011 Jeep Cherokee Overland 2012 Jeep Mighty FC : inspired by the 1956 to 1965 Forward Control vehicles Jeep sold 2012
Jeep J - 12 Concept : recalling the 1962 - 1971 Gladiator pickups 2013 Jeep Wrangler Mopar Recon 2013 Jeep Grand Cherokee Trailhawk EcoDiesel 2013 Jeep Wrangler
Stitch 2013 Jeep Wrangler Flattop : featuring a one - piece ,
</item 2>

<item 3>
Jeep
Please consider summarizing the material while citing sources as needed . ( April 2018 ) 1944 CJ - 1 prototype 1949 Alcoa Aluminum - bodied Jeepster Coupe (
prototype ) 1949 / 1950 X-98 prototype ; with flat fenders , but a rounded hood and grille like the CJ - 5 , it may have been the first F - head - powered Jeep
1950 CJ - 4 prototype 1950 CJ - 4 M prototype 1950 CJ - 4 MA prototype 1952 CJ Coiler : experimental design for an all independent suspension , with portal -
hub swing - axles and coil - springs 1958 DJ - 3A Pickup : Prototype pickup truck version of the DJ - 3A 1958 Jeep Creep : prototype utility vehicle ; several
versions built for tests , including a Postal rig and an aircraft tug 1959 Jeep J - 100 Malibu and Berkeley : Later developed into the Wagoneer 1960 Jeep Wide -
Trac : Concept for developing a low - cost vehicle for third - world countries 1962 The Brazilian Jeepster ( prototype ) 1963 Jeep XM - 200 : J200 based concept
for developing a
</item 3>

<item 4>
Jeep
Segar , as early as mid-March 1936 . Eugene the Jeep was Popeye 's `` jungle pet '' and was `` small , able to move between dimensions and could solve seemingly
impossible problems . '' The word `` jeep '' however , was used as early as World War I , as US Army slang for new uninitiated recruits , or by mechanics to
refer to new unproven vehicles . In 1937 , tractors which were supplied by Minneapolis Moline to the US Army were called jeeps . A precursor of the Boeing B -
17 Flying Fortress was also referred to as the jeep . Words of the Fighting Forces by Clinton A. Sanders , a dictionary of military slang , published in 1942 ,
in the library at The Pentagon gives this definition : Jeep : A four - wheel drive vehicle of one - half - to one - and - one - half - ton capacity for
reconnaissance or other army duty . A term applied to the bantam - cars , and occasionally to other motor vehicles ( U.S.A. ) in the Air Corps , the Link
Trainer ; in the armored forces , the 1⁄2 - ton command vehicle .
</item 4>

<item 5>
Jeep
windowless hardtop 2014 Jeep Wrangler Level Red 2014 Jeep Cherokee Dakar 2014 Jeep Wrangler MOJO 2015 Jeep Chief 2015 Jeep Wrangler Africa 2015 Jeep Wrangler
Red Rock Responder 2015 Jeep Staff Car : a tribute to Jeep 's military history starting with WWII Current models The Jeep brand currently produces five models ,
but 8 vehicles are under the brand name or use the Jeep logo : Jeep Renegade BU : Subcompact Sport Utility Vehicle Jeep Wrangler JK : Standard wheelbase Compact
Sport utility vehicle , 2 - door version JK Unlimited : Long wheelbase Mid-Size sport utility vehicle , 4 - door version J8 : Mid-Size military sport utility
vehicle ; Produced by AIL , AAV , and AEV . TJL : Compact pickup truck , 2 - door version ; Produced by AAV .
</item 5>

<item 6>
Jeep
Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep
's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in
2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone ,
over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth
between $22 and $33.5 billion -- slightly more than all of FCA ( US ) . Prior to 1940 the term `` jeep '' had been used as U.S.
</item 6>

<item 7>
Jeep
Off - road abilities Jeep Wrangler off - roading . Jeep advertising has always emphasized the brand 's vehicles ' off - road capabilities . Today , the Wrangler
is one of the few remaining four - wheel - drive vehicles with solid front and rear axles . These axles are known for their durability , strength , and
articulation . New Wranglers come with a Dana 44 rear differential and a Dana 30 front differential . The upgraded Rubicon model of the JK Wrangler is equipped
with electronically activated locking differentials , Dana 44 axles front and rear with 4.10 gears , a 4 : 1 transfer case , electronic sway bar disconnect and
heavy duty suspension . Another benefit of solid axle vehicles is they tend to be easier and cheaper to `` lift '' with aftermarket suspension systems . This
increases the distance between the axle and chassis of the vehicle . By increasing this distance , larger tires can be installed , which will increase the
ground clearance , allowing it to traverse even larger and more difficult obstacles . In addition to higher ground clearance , many owners aim to increase
suspension articulation or `` flex '' to give their Jeeps greatly improved off - road capabilities .
</item 7>

<item 8>
Jeep
France -- Licence produced jeeps : Hotchkiss M201 and by Cournil ( now Auverland ) -- 1952 -- 1962 India -- Mahindra & Mahindra Limited -- 1960s - current Iran
-- Pars Khodro , ShahBaaz , Sahra , and Ahoo -- ShahBaaz based on DJ series , Sahra based on Jeep Wrangler and CJ series , and Ahoo based on Wagoneer Israel --
Automotive Industries which produces the AIL Storm ( Sufa ) series of Jeep Wrangler - derivatives Italy -- 1950s Japan -- Mitsubishi Jeeps -- 1953 -- 1998 Korea
-- Asia Motors , Ltd , Dong A Motors ( SsangYong Motor Company ) and Kia . ( do n't use Jeep name ) -- 1980s - current Mexico -- VAM Jeeps -- 1946 -- 1987
Netherlands -- NEKAF - JEEP Nederlandse Kaiser - Frazer -- 1954 - 1990s Philippines -- Jeepneys ; MD Juan Willys MB. ; `` E-jeepneys '' or minibuses , LSV ( low
- speed vehicles ) which uses electricity .
</item 8>

<item 9>
Jeep
TJL : Compact pickup truck , 2 - door version ; Produced by AAV . JL : Short ( 2 - door ) and long ( 4 - door ) wheelbase SUV ; in production since November
2017 Jeep Grand Cherokee : Mid-size sport utility vehicle Jeep Compass : Compact sport utility vehicle Jeep Cherokee KL : Mid-size sport utility vehicle Future
models Jeep Wagoneer / Grand Wagoneer : Full - Size SUVs expected for 2021 . Jeeps built outside the U.S.A. The Troller T4 Mahindra & Mahindra Limited Indian
Jeep Jeeps have been built and / or assembled around the world by various companies . Argentina -- IKA Jeeps 1956 -- current ; now owned by Chrysler Australia
-- Willys Motors Australia -- 1940s -- 1980s Brazil -- Willys Overland do Brasil , purchased by Ford to become Ford do Brasil -- 1957 -- 1985 built the Jeep
Rural from 1960 -- 1977 , and the Troller T4 is a fiberglass bodied Jeep version built in Brazil . Troller was purchased by Ford do Brasil in 2007 .
</item 9>

<item 10>
Jeep
Please consider summarizing the material while citing sources as needed . ( December 2017 ) Main article : List of Jeep vehicles Jeep CJ Main article : Jeep CJ
( Civilian Jeep ) 1982 Jeep Scrambler The CJ ( for `` Civilian Jeep '' ) series were literally the first `` Jeep '' branded vehicles produced for the civilian
public , beginning in 1945 with the CJ - 2A , followed by the CJ - 3A in 1949 and the CJ - 3B in 1953 . These early Jeeps are commonly referred to as ``
flatfenders '' because their front fenders were flat and rectangular across , like on their military forebears , the Willys MB and identical Ford GPW models .
The CJ - 4 exists only as a 1951 prototype , and is the `` missing link '' between the flat - fendered CJ - 2A and CJ - 3B and the round - fendered CJ - 5 first
introduced in 1955 .
</item 10>

<item 11>
Jeep
Jeep - wikipedia Jeep Jump to : navigation , search This article is about the U.S. motor manufacturing company . For the original World War II Jeep , see Willys
MB . For other uses , see Jeep ( disambiguation ) . Jeep Type Division Industry Automotive Founded 1943 trademark application 1945 first civilian Jeep launched
Headquarters Toledo , Ohio , U.S. Area served Worldwide Key people Michael Manley ( CEO of Jeep division ) Sergio Marchionne ( CEO of FCA US LLC ) Products
Sport utility vehicles Luxury vehicles Owner Fiat Chrysler Automobiles Parent Willys - Overland ( 1943 - 1953 ) Kaiser - Jeep ( 1953 - 1970 ) American Motors
Corporation ( 1970 - 1986 ) Chrysler ( 1987 - present ) Website jeep.com Jeep is a brand of American automobiles that is a division of FCA US LLC ( formerly
Chrysler Group , LLC ) , a wholly owned subsidiary of Fiat Chrysler Automobiles . Jeep has been a part of Chrysler since 1987 , when Chrysler acquired the Jeep
brand , along with remaining assets , from its previous owner : American Motors Corporation ( AMC ) .
</item 11>

<item 12>
Jeep
With its solid axles and open top , the Wrangler has been called the Jeep model that is as central to the brand 's identity as the rear - engined 911 is to
Porsche . At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps
have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles
have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are
suitable for use on rough terrain . Contents ( hide ) 1 World War II Jeeps 1.1 Development -- 1 . Bantam Reconnaissance Car 1.2 Development -- 2 . Enter Willys
and Ford 1.3 Full production -- Willys MB and Ford GPW 2 Post-war military Jeeps 2.1 CJ - V35 / U 2.2 M715 3 Jeep etymology 4 Brand , trademarks and image 4.1
Off - road abilities 5 Company history and ownership 5.
</item 12>

<item 13>
Jeep
2 - door version ; produced by AEV with the Jeep logo . 2007 -- 2018 Wrangler JK 2007 -- 2009 JK Rubicon , Sahara , X 2010 JK Rubicon , Sahara , Mountain ,
Islander , and Sport Editions 2011 70th Anniversary , Call of Duty : Black Ops , Mojave , and Oscar Mike Military ( 200 made ) Editions 2011 JK - 8 Independence
-- a MOPAR JK pick - up conversion kit , mirroring the 1980s CJ - 8 Scrambler pick - up 2013 Rubicon 10th Anniversary Edition 2013 - 2017 Brute Double Cab :
Pickup truck , 4 - door version , produced by American Expedition Vehicles 2014 Willys Wheeler Edition 2017 -- Jeep Wrangler JL Grand Cherokee Main article :
Jeep Grand Cherokee 1st generation Grand Cherokee ZJ . 2008 - 2010 WK Grand Cherokee .
</item 13>

<item 14>
Jeep
0 5 6 7 8 9 0 5 6 7 8 9 0 5 6 7 8 Traditional CJ - 5 CJ - 7 Wrangler ( YJ ) Wrangler ( TJ ) Wrangler ( JK ) Wrangler ( JL ) Wrangler Unlimited ( LJ ) Wrangler
Unlimited ( JKU ) Wrangler Unlimited ( JLU ) Subcompact crossover Renegade ( BU ) Compact crossover Compass ( MK49 ) Compass ( MP ) Patriot ( MK74 ) Mid-size
crossover Cherokee ( KL ) Compact SUV Cherokee / Wagoneer ( XJ ) Liberty / Cherokee ( KJ ) Liberty / Cherokee ( KK ) Mid-size SUV Grand Cherokee / Grand
Wagoneer ( ZJ ) Grand Cherokee ( WJ ) Grand Cherokee ( WK ) Grand Cherokee ( WK2 ) Commander ( XK ) Full - size SUV Cherokee ( SJ ) Wagoneer / Grand Wagoneer (
SJ ) Compact pickup CJ - 8 ( Scrambler ) Comanche ( MJ ) Midsize pickup CJ - 10 Scrambler ( JT ) Full - size pickup J - Series FCA US LLC Marques Current
Chrysler Dodge Jeep Ram Fiat Automobiles ( USA ) Defunct AMC ( 1966
</item 14>

<item 15>
Jeep
Prior to 1940 the term `` jeep '' had been used as U.S. Army slang for new recruits or vehicles , but the World War II `` jeep '' that went into production in
1941 specifically tied the name to this light military 4x4 , arguably making them the oldest four - wheel drive mass - production vehicles now known as SUVs .
The Jeep became the primary light 4 - wheel - drive vehicle of the United States Army and the Allies during World War II , as well as the postwar period . The
term became common worldwide in the wake of the war . Doug Stewart noted : `` The spartan , cramped , and unstintingly functional jeep became the ubiquitous
World War II four - wheeled personification of Yankee ingenuity and cocky , can - do determination . '' The Jeep marque has been headquartered in Toledo , Ohio
, ever since Willys - Overland launched production of the first CJ or Civilian Jeep branded models there in 1945 . Its replacement , the conceptually consistent
Jeep Wrangler series , remains in production since 1986 .
</item 15>

<item 16>
Jeep
trademarks and image 4.1 Off - road abilities 5 Company history and ownership 5.1 Ownership chronology 6 Military Jeeps model list 7 Civilian Jeeps model list
7.1 Jeep CJ 7.2 Willys Jeep Station Wagon and Truck 7.3 Willys / Jeep Jeepster & ( Jeepster ) Commando 7.4 Jeep Forward Control 7.5 Jeep DJ and Fleetvan 7.6 SJ
Wagoneer , Cherokee and pickups 7.7 Jeep Cherokee ( XJ ) and Comanche 7.8 Jeep Wrangler 7.9 Grand Cherokee 7.10 Jeep Liberty / Cherokee 7.11 Jeep Commander 7.12
Jeep Compass and Patriot platform 7.13 Concepts and prototypes 8 Current models 9 Future models 10 Jeeps built outside the USA 11 Jeep apparel and sponsorships
12 See also 13 References 14 External links World War II Jeeps Main article : Willys MB Bantam BRC 40 Ford Pygmy Dashboard of World War II era jeep . Jeep with
50 cal . Browning machine gun Development -- 1 .
</item 16>

<item 17>
Jeep
Jeep Ecco 1997 Jeep Cherokee Casablanca : A special edition of Cherokee , never produced 1997 Jeep Wrangler Ultimate Rescue : A tuned version of a regular TJ
Wrangler developed for SEMA show 1997 Fender Jeep Wrangler 1997 Jeep Dakar : A fused version of a XJ Cherokee and TJ Wrangler 1997 Jeep Icon : A design study
for the next - generation Wrangler 1999 Jeep Commander : methanol fuel cell drive train with electric motors 1999 Jeep Journey 1999 Jeep Jeepster Concept 2000
Jeep Cherokee Total Exposure 2000 Jeep Varsity : Subsequently , put into production as the Compass 2000 Jeep Commander Concept : Subsequently ,
</item 17>

<item 18>
Jeep
Also referred to as `` any small plane , helicopter , or gadget . '' This definition is supported by the use of the term `` jeep carrier '' to refer to the Navy
's small escort carriers . Early in 1941 , Willys - Overland demonstrated the vehicle 's off - road capability by having it drive up the steps of the United
States Capitol , driven by Willys test driver Irving `` Red '' Hausmann , who had recently heard soldiers at Fort Holabird calling it a `` jeep . '' When asked
by syndicated columnist Katharine Hillyer for the Washington Daily News ( or by a bystander , according to another account ) what it was called , Hausmann
answered , `` It 's a jeep . '' Katharine Hillyer 's article was published nationally on February 19 , 1941 , and included a picture of the vehicle with the
caption : LAWMAKERS TAKE A RIDE - With Senator Meade , of New York , at the wheel , and Representative Thomas , of New Jersey , sitting beside him , one of the
Army 's new scout cars , known as `` jeeps '' or `` quads '' , climbs up the Capitol steps in a demonstration yesterday .
</item 18>

<item 19>
Jeep
It is reported that there are between 600 and 1,500 such outlets in China , vastly outnumbering the number of Jeep auto dealers in the country . In April 2012
Jeep signed a shirt sponsorship deal worth € 35m ( $45 m ) with Italian football club Juventus . In August 2014 Jeep signed a sponsorship deal with Greek
football club AEK Athens F.C. . See also AMC and Jeep transmissions Criticism of sport utility vehicles Jeep four - wheel - drive systems Jeep Jamboree : Off
Road Adventure , a video game based on the then - current Jeep Wrangler YJ model Jeep Thrills Jeep parade Jeep trail Jeepney List of automobile manufacturers of
the United States References Inline ^ Jump up to : Statham , Steve ( 2002 ) . Jeep Color History . MBI Publishing . pp. 26 -- 27 . ISBN 978 - 0 - 7603 - 0636 -
9 . Retrieved 28 October 2010 . Jump up ^ `` Chrysler 8 - K / A SEC filing '' ( PDF ) . secdatabase.com. 3 December 2012 .
</item 19>

<item 20>
Jeep
5 Main articles : Jeep Cherokee ( XJ ) and Jeep Comanche 1984 -- 2001 XJ Cherokee 1984 -- 1990 XJ Wagoneer 1984 -- 1985 Broughwood 1984 -- 1990 Limited 1986 --
1992 Jeep Comanche ( MJ ) Jeep Wrangler 1989 Jeep Wrangler YJ Islander 1997 Jeep Wrangler TJ 2016 Jeep Wrangler JK Unlimited ( MIAS ' 16 ) Jeep Wrangler Main
article : Jeep Wrangler 1987 -- 1995 Jeep Wrangler YJ 1991 -- 1993 Renegade 1988 -- 1995 Wrangler Long -- Venezuela 1995 Wrangler Rio Grande 1997 -- 2006
Wrangler TJ 2002 TJ Se , X , Sport , Sahara models 2003 TJ Rubicon , Rubicon Tomb Raider Edition , Sahara , Sport , X , Se models , Freedom Edition 2004 -- 2006
TJ Long Wheel Base ( LJ ) Unlimited ( 15 '' Longer than a standard TJ ) Rubicon , Sport , X , Se models 2004 -- 2005 Willys Edition ( 2004 -- 1997 made ,
</item 20>
=== END ITEM id=aed10d3b356680f9 ===

=== ITEM id=c216eea57d234f85 ===
Gold sentences and facts:
Sentence 0:  It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip Island.
  Fact 0.0: The area covers 1,383 sqkm.
  Fact 0.1: The area is south east of Melbourne.
  Fact 0.2: The area stretches from outer suburban Pakenham through rural areas.
  Fact 0.3: The area stretches to the coast at Inverloch and Phillip Island.
Sentence 1:  It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi, and part of suburban Pakenham.
  Fact 1.0: The area includes the town of Bass.
  Fact 1.1: The area includes the town of Cape Patterson.
  Fact 1.2: The area includes the town of Corinella.
  Fact 1.3: The area includes the town of Cowes.
  Fact 1.4: The area includes the town of Grantville.
  Fact 1.5: The area includes the town of Inverloch.
  Fact 1.6: The area includes the town of Kilcunda.
  Fact 1.7: The area includes the town of Koo Wee Rup.
  Fact 1.8: The area includes the town of Lang Lang.
  Fact 1.9: The area includes the town of Rhyll.
  Fact 1.10: The area includes the town of San Remo.
  Fact 1.11: The area includes the town of Ventnor.
  Fact 1.12: The area includes the town of Wonthaggi.
  Fact 1.13: The area includes part of suburban Pakenham.
Sentence 2: Pakenham is a satellite suburb of Melbourne on the edge of the West Gippsland region of Victoria, Australia, 56 km south-east of Melbourne's Central Business District, located within the Shire of Cardinia local government area.
  Fact 2.0: Pakenham is a satellite suburb of Melbourne.
  Fact 2.1: Pakenham is on the edge of the West Gippsland region of Victoria, Australia.
  Fact 2.2: Pakenham is 56 km south-east of Melbourne's Central Business District.
  Fact 2.3: Pakenham is located within the Shire of Cardinia local government area.

Retrieved items:
<item 1>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 1>

<item 2>
Low Transit Industries
Low Transit Industries was an independent record label founded in Melbourne, Australia in 1999 by Darren Smallman (BATTLE WORLDWIDE) and Simon Baird.

 The label toured and released bands across the world until 2010 when the partners closed operations due to Darren Smallman moving to the UK where he now runs
BATTLE WORLDWIDE which is a record label, book publisher, music publisher and PR services company.
</item 2>

<item 3>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 3>

<item 4>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 4>

<item 5>
Electoral district of Broken Hill
Broken Hill was an electoral district of the Legislative Assembly in the Australian state of New South Wales.

 From 1894 to 1913, the Broken Hill district was covered by the electoral districts of "Broken Hill", Willyama and Sturt.

 In the 1912 redistribution, the electoral district of "Broken Hill" was abolished and absorbed into "Willyama" and "Sturt".

 In 1920, "Willyama", "Sturt" and the electoral district of Cobar were combined to create a three-member "Sturt".

 In 1927, single-member electorates were recreated and the city of Broken Hill was split between "Sturt" and Murray.

 From 1932, the city of Broken Hill was split between "Sturt" and Cobar.

 In 1968 "Sturt" was renamed Broken Hill and included all of the city of Broken Hill.

 In 1999, it was merged with part of "Murray" and renamed the electoral district of Murray-Darling.
</item 5>

<item 6>
Electoral district of Nunawading
The electoral district of Nunawading was an electoral district of the Legislative Assembly in the Australian state of Victoria, located in the eastern Melbourne
suburb of Nunawading.

 A notable former member was future Prime Minister, Robert Menzies.
</item 6>

<item 7>
Electoral district of North Eastern Boroughs
North Eastern Boroughs was an electoral district of the Legislative Assembly in the Australian state of New South Wales from 1856 to 1859 that included the
towns of Newcastle, Stockton and Raymond Terrace.

 It was partly replaced by the electoral district of Newcastle and the electoral district of Hunter.
</item 7>

<item 8>
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 8>

<item 9>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 9>

<item 10>
Electoral district of Tullamarine
Electoral district of Tullamarine was an electoral district of the Legislative Assembly in the Australian state of Victoria.

 The district centred on the suburb of Tullamarine, about 17km north-west of Melbourne.
</item 10>

<item 11>
Electoral district of Braidwood
Braidwood was an electoral district of the Legislative Assembly in the Australian state of New South Wales between 1859 and 1904, which included the town of
Braidwood.

 It replaced parts of the electoral district of United Counties of Murray and St Vincent and the electoral district of Southern Boroughs.

 In 1904 it was largely absorbed into the electoral district of Queanbeyan.
</item 11>

<item 12>
RAAF Base Amberley
RAAF Base Amberley (ICAO: YAMB) is a Royal Australian Air Force (RAAF) military airbase located 8 km southwest of Ipswich, Queensland in Australia and 50 km
southwest of Brisbane.

 It is currently home to No. 1 Squadron and No. 6 Squadron (operating the F/A-18F Super Hornet), No. 33 Squadron (taking delivery of the Airbus KC-30A) and No.
36 Squadron (operating the Boeing C-17 Globemaster III jet transport).

 Amberley is also home to Army units making up the 9th Force Support Battalion (9FSB).

 Located on 1600 ha , RAAF Amberley is the largest operational base in the RAAF, employing over 5,000 uniformed and civilian personnel.

 There are a variety of other formations on the base such as training colleges and maintenance areas.

 Amberley's largest squadron in terms of personnel is No. 382 Expeditionary Combat Support Squadron RAAF (ECSS) providing both garrison and deployed combat
support.
</item 12>

<item 13>
Barry Way
The Barry Way is a partly unsealed alpine road running from Jindabyne southwest to the Victorian border, where it becomes the Snowy River Road.

 It eventually leads to Buchan, a total distance of 170 kilometres with no services or towns.

 It is sealed for the first 27 kilometres from Jindabyne, becoming unsealed at Ingebirah Gap, remaining so as far as the Victorian border.

 The road passes through some very remote and unspoilt wilderness in the Australian Alps.

 The scenery along the road provides views of the Snowy River valley and the surrounding mountains.

 There are a number of campsites along the road, from Jacobs River southwards.

 During the summer months, the weather on the Barry Way can be extremely hot and the sun's rays powerful whilst in winter the road can be closed for
considerable amounts of time due to heavy snowfalls and dangerous ice.

 At the NSW/VIC border, the Barry Way becomes known as Snowy River Road and continues southward into the Gippsland region of Victoria.
</item 13>

<item 14>
Spencer Park, Queensland
Spencer Park (currently known as Corporate Travel Management Stadium) is a football stadium located in the suburb of Newmarket, north of Brisbane, Queensland,
Australia.

 It is home to National Premier Leagues Queensland team Brisbane City FC.

 The stadium, while officially holding 10,000, seats only 3,000 under the grandstand, the "Gino Merlo Stand".

 The stadium opened in 1963 on the site of an old Brisbane City Council waste disposal site, and underwent a major renovation in 1981 with the construction of
the Gino Merlo Stand.

 The stadium is home to La Rustica restaurant, where traditional Italian foods, including pizza, are served.
</item 14>

<item 15>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 15>

<item 16>
Electoral district of Emerald Hill
Emerald Hill was an electoral district of the Victorian Legislative Assembly, Australia.

 It covered part of the inner-city suburb South Melbourne and consisted part of the previous Electoral district of South Melbourne which was abolished in 1859.

 (The other part of the South Melbourne electorate became the Electoral district of Sandridge).
</item 16>

<item 17>
Officer, Victoria
Officer is a satellite suburb of Melbourne, Victoria, Australia, 54 km south-east of Melbourne's Central Business District, located within the Shire of Cardinia
local government area.

 Officer recorded a population of 7,133 at the 2016 Census.
</item 17>

<item 18>
Beaconsfield, Victoria
Beaconsfield is a satellite suburb of Melbourne, Victoria, Australia, 46 km south-east of Melbourne's Central Business District, located within the Shire of
Cardinia local government area.

 Beaconsfield recorded a population of 6,714 at the 2016 Census.
</item 18>

<item 19>
John Hatton (politician)
John Edward Hatton AO (born 29 May 1933) is former Australian politician, and a National Trust of Australia nominated Australian Living Treasure.

 He was the independent member of the Legislative Assembly of the New South Wales parliament for the seat of South Coast from 1973 to 1995.

 Notably, the allegations about police corruption Hatton raised in Parliament resulted in the Wood Royal Commission.

 He is currently a social activist in his local community.
</item 19>

<item 20>
Pakenham, Victoria
Pakenham is a satellite suburb of Melbourne on the edge of the West Gippsland region of Victoria, Australia, 56 km south-east of Melbourne's Central Business
District, located within the Shire of Cardinia local government area.

 Pakenham recorded a population of 46,421 at the 2016 Census.
</item 20>
=== END ITEM id=c216eea57d234f85 ===

=== ITEM id=ed5ee3c78fcb13a8 ===
Gold sentences and facts:
Sentence 0: Fortnite is set in contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to attack the remainder . Considered by Epic as a cross between Minecraft and Left 4 Dead , Fortnite has up to four players cooperating on various missions on randomly - generated maps to collect resources , build fortifications around defensive objectives that are meant to help fight the storm and protect survivors , and construct weapons and traps to engage in combat with waves of these creatures that attempt to destroy the objectives . Players gain rewards through these missions to improve their hero characters , support teams , and arsenal of weapon and trap schematics to be able to take on more difficult missions . The game is supported through microtransactions to purchase in - game currency that can be used towards these upgrades .
  Fact 0.0: Fortnite is set in contemporary Earth.
  Fact 0.1: A sudden appearance of a worldwide storm causes 98% of the world's population to disappear.
  Fact 0.2: Zombie-like creatures rise to attack the remainder of the population.
  Fact 0.3: Epic considers Fortnite a cross between Minecraft and Left 4 Dead.
  Fact 0.4: Fortnite has up to four players cooperating on various missions.
  Fact 0.5: The missions are on randomly generated maps.
  Fact 0.6: Players collect resources in the missions.
  Fact 0.7: Players build fortifications around defensive objectives.
  Fact 0.8: The fortifications are meant to help fight the storm and protect survivors.
  Fact 0.9: Players construct weapons and traps.
  Fact 0.10: Players engage in combat with waves of zombie-like creatures.
  Fact 0.11: The creatures attempt to destroy the objectives.
  Fact 0.12: Players gain rewards through the missions.
  Fact 0.13: Rewards are used to improve hero characters, support teams, and arsenal of weapon and trap schematics.
  Fact 0.14: The rewards help players take on more difficult missions.
  Fact 0.15: The game is supported through microtransactions.
  Fact 0.16: Microtransactions purchase in-game currency.
  Fact 0.17: In-game currency can be used towards these upgrades.
Sentence 1: Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements , claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ? But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the usual . '' Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy development period was due to `` very good reasons . ''
  Fact 1.0: Fortnite was first revealed at the 2011 Spike Video Game Awards (VGA).
  Fact 1.1: Epic's former design director Cliff Bleszinski introduced a trailer for the game at the 2011 Spike Video Game Awards.
  Fact 1.2: Donald Mustard, creative lead at Epic, said in 2017 that the announcement was three weeks after we came up with the idea, before we even made the game.
  Fact 1.3: Fortnite started out as an internal game jam project.
  Fact 1.4: Fortnite represents a departure from the company's previous work.
  Fact 1.5: Bleszinski said Epic wanted to switch things up a little bit and do something different and fun with Fortnite.
  Fact 1.6: Bleszinski described Fortnite as a world where you explore, you scavenge, you build and ultimately you survive.
  Fact 1.7: In an interview with Engadget, Bleszinski claimed the game would be different from the Gears of War series.
  Fact 1.8: Bleszinski said there are no dudebros in Fortnite.
  Fact 1.9: Bleszinski said Gears has been amazing for the team.
  Fact 1.10: Bleszinski said it is fun to stretch the team's wings and do something a little different from the usual.
  Fact 1.11: Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized they announced this game too soon.
  Fact 1.12: Mike Fischer said the lengthy development period was due to very good reasons.

Retrieved items:
<item 1>
Fortnite
Jump up ^ Brown , Fraser ( December 10 , 2014 ) . `` Epic pulls back the curtain ( and flesh ) on Fortnite 's monster design '' . PCGamesN . Archived from the
original on July 30 , 2017 . Retrieved July 29 , 2017 . Jump up ^ Greening , Chris ( October 22 , 2016 ) . `` Game Releases Calendar : 2016 Edition '' . Game
Music Online . Archived from the original on September 30 , 2017 . Retrieved July 16 , 2017 . Jump up ^ McWhertor , Michael ( July 12 , 2012 ) . `` Epic Games '
' Fortnite ' will be the developer 's first Unreal Engine 4 game '' . Polygon . Archived from the original on July 30 , 2017 . Retrieved August 1 , 2017 . Jump
up ^ Makuch , Eddie ( July 12 , 2013 ) . `` Epic : Fortnite is `` Minecraft meets Left 4 Dead '' `` . GameSpot . Archived from the original on March 27 , 2015 .
</item 1>

<item 2>
Fortnite
To help with this transition , the company brought in Tencent who had several games operating under this model . As part of this agreement , Tencent bought a
significant share of ownership in Epic Games through stock acquisition around June 2012 . The shifting of Epic 's approach through Tencent led to the departure
of some high - level staff later that year , including Bleszinski . Fortnite was seen as the spearhead for Epic 's games - as - a-service model as they
collaborated with Tencent . This caused some road bumps in the development of Fortnite , according to Mustard . Fortnite 's development was also slowed as it
was used as the testing ground for the new features of the Unreal 4 engine . By November 2013 , Epic confirmed that Fortnite would not release that year , nor
offered a target released date , though affirmed the game was still in development by several of its studios . Fortnite was a feature in the May 2014 issue of
Game Informer , revealing that the title would be released as a free - to - play game . By 2014 , Fortnite was at a `` pretty functional prototype '' with most
of the Unreal 4 engine elements smoothed out , according to Mustard .
</item 2>

<item 3>
Fortnite
Engadget . Archived from the original on October 1 , 2017 . Retrieved July 24 , 2017 . Jump up ^ Orland , Kyle ( June 8 , 2015 ) . `` Hands - on : Fortnite is
an overwhelming zombie defense experience '' . Ars Technica . Archived from the original on December 8 , 2017 . Retrieved December 7 , 2017 . Jump up ^ Yin -
Pool , Wesley ( December 12 , 2011 ) . `` Epic reveals Minecraft inspiration for Fortnite '' . Eurogamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ Rigney , Ryan ( July 12 , 2012 ) . `` First Screens : Epic 's Fortnite Is the First Unreal Engine 4 Game '' . Wired .
Archived from the original on December 22 , 2016 . Retrieved November 29 , 2017 . Jump up ^ Hafer , T.J. ( July 12 , 2012 ) .
</item 3>

<item 4>
Fortnite
Epic Games Vice President of Publishing Mike Fischer said in 2015 that Epic recognized that they `` announced this game too soon '' , and that its lengthy
development period was due to `` very good reasons . '' As the game was at its very preliminary stages at the VGA reveal , the goal of this reveal was to seek
public interest in the title and potential publishing partners as to decide on the game 's release platforms and timeframe . During the July 2012 San Diego
Comic Con , Epic announced that Fortnite would be an exclusive personal computer title , and the first one to be developed by Epic using their new Unreal 4 game
engine , with a planned release in 2013 . The game 's development was originally started in the Unreal 3 engine , but as they progressed , they had seen the
opportunity to work in several of the new feature sets and scripting language offered by Unreal 4 for Fortnite , while still running on most personal computers
at that time .
</item 4>

<item 5>
Fortnite
Retrieved April 24 , 2018 . Jump up ^ Retail versions published by Gearbox Publishing External links Official website ( hide ) Epic Games Games Jazz Jackrabbit
series Jazz Jackrabbit Jazz Jackrabbit 2 Unreal series Unreal Tournament ( 1999 ) Tournament 2003 Championship Tournament 2004 Championship 2 : The Liandri
Conflict Tournament 3 Tournament ( upcoming ) Gears of War series Gears of War Gears of War 2 Gears of War 3 Gears of War : Judgment Infinity Blade series
Infinity Blade Infinity Blade II Infinity Blade III Other games ZZT Jill of the Jungle Kiloblaster Silverball Xargon Extreme Pinball 7th Legion Age of Wonders
Shadow Complex Bulletstorm Robo Recall Paragon Fortnite ( Battle Royale ) Subsidiaries Current Chair Entertainment Former Safari Software Impossible Studios
Titan Studios Pitbull Studio People Can Fly People Current Tim Sweeney Mark Rein Steve Polge Sjoerd De Jong Former Rod Fergusson Cliff Bleszinski Mike Capps
Technology Unreal Engine Epic Citadel Related List of Unreal Engine games Make Something Unreal Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
Fortnite
Considered by Epic as a cross between Minecraft and Left 4 Dead , Fortnite has up to four players cooperating on various missions on randomly - generated maps
to collect resources , build fortifications around defensive objectives that are meant to help fight the storm and protect survivors , and construct weapons and
traps to engage in combat with waves of these creatures that attempt to destroy the objectives . Players gain rewards through these missions to improve their
hero characters , support teams , and arsenal of weapon and trap schematics to be able to take on more difficult missions . The game is supported through
microtransactions to purchase in - game currency that can be used towards these upgrades . A standalone mode , Fortnite Battle Royale , based on the battle
royale game genre but based on the core Fortnite gameplay , was released for the same platforms in September 2017 .
</item 6>

<item 7>
List of Tom and Jerry characters
Like many other early human characters , her face was never shown . Chuck Jones era ( edit ) The following characters were introduced in the theatrical shorts
that were produced by Chuck Jones in the 1960s . Tiny bulldog ( edit ) This nameless mouse - sized bulldog , designed similarly to Spike the Bulldog , is Jerry
's pet dog companion in only two shorts : The Cat 's Me - Ouch and Purr - Chance to Dream . His role is similar to Spike in cartoons such as The Bodyguard , Fit
To Be Tied , and Much Ado About Mousing , which is to defend Jerry against Tom . He is presumably the oldest son of Spike before Tyke , and this could be
identified by his looks and personality that is similar to his father Spike . Unlike Spike and Tyke he has a big bite ( similar to those of Looney Tunes '
Tasmanian Devil ) . Porpoise ( edit ) A shark who tries to eat Tom and Jerry . He appears in Cannery Rodent , Puss ' n ' Boats , Filet Meow and Surf - Bored Cat
.
</item 7>

<item 8>
Fortnite
^ Jump up to : Good , Owen ( July 8 , 2014 ) . `` Epic 's free - to - play Fortnite delivers a suspense - filled finish '' . Polygon . Archived from the
original on October 2 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Orland , Kyle ( September 18 , 2017 ) . `` Fortnite devs inadvertently prove
cross-console play is possible '' . Ars Technica . Archived from the original on September 18 , 2017 . Retrieved September 18 , 2017 . Jump up ^ Boyd , Jordan (
August 19 , 2017 ) . `` Fortnite Celebrates One Million Players ; New Survival Mode Announced '' . Dualshockers . Archived from the original on August 19 , 2017
. Retrieved August 19 , 2017 . Jump up ^ Eurogamer staff ( December 27 , 2017 ) . `` Eurogamer 's Top 50 Games of 2017 : 40 -- 31 '' . Eurogamer .
</item 8>

<item 9>
Fortnite
Epic 's Ed Zobrist said that as of March 2018 that the retention rates for `` Save the World '' have been high , and have grown since the release of Fortnite
Battle Royale , and the company has since improved communications with the player base , such as providing development road maps and known bug lists . Art and
design In their initial prototypes of the game , Epic had used creepier and darker designs for the husks and other enemies . Bleszinski said that they found
this to create an `` exhaustive environment '' that was too grim , and designed to take the design in a more cartoonish approach , while still remaining creepy
, so that players would enjoy spending time in the game 's world , without competing with games like DayZ . They used works from Pixar , Tim Burton , and Looney
Tunes as inspiration for the designs . Fortnite uses procedural generation to build out the maps for each mission . The game also includes an `` AI director ''
that monitors how players are progressing , and alters the challenges of the monsters it sends out to the players based on that progression , easing off if
players are having greater difficulty in surviving .
</item 9>

<item 10>
Fortnite
Retrieved July 23 , 2017 . ^ Jump up to : McWhertor , Michael ( December 1 , 2014 ) . `` Epic Games kicks off Fortnite alpha on Dec. 2 '' . Polygon . Archived
from the original on May 22 , 2015 . Retrieved May 3 , 2015 . Jump up ^ S. Good , Owen ( March 24 , 2015 ) . `` Fortnite kicks off second closed alpha with a
livestream this afternoon '' . Polygon . Archived from the original on July 29 , 2017 . Retrieved July 23 , 2017 . Jump up ^ Tach , Dave ( June 8 , 2015 ) . ``
Epic 's Fortnite coming to Mac , beta hits this fall '' . Polygon . Archived from the original on July 29 , 2017 . Retrieved July 10 , 2017 . Jump up ^ Pereira
, Chris ( March 17 , 2016 ) . `` Epic 's Fortnite Still in Development , But Paragon Comes First '' . GameSpot .
</item 10>

<item 11>
Fortnite
( July 12 , 2012 ) . `` Fortnite will be a PC exclusive and Epic 's first Unreal Engine 4 game '' . PC Gamer . Archived from the original on December 1 , 2017 .
Retrieved November 29 , 2017 . Jump up ^ McGee , Maxwell ( July 13 , 2012 ) . `` Epic 's Cliff Bleszinski and Tanya Jessen Talk Up Fortnite '' . GameSpot .
Archived from the original on February 6 , 2018 . Retrieved November 29 , 2017 . ^ Jump up to : Purchase , Robert ( September 1 , 2012 ) . `` Fortnite detailed
at PAX Prime ; Minecraft meets DayZ '' . Eurogamer . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Sheridan ,
Connor ( November 1 , 2013 ) . `` People Can Fly working on Fortnite , renamed Epic Games Poland '' . GamesRadar . Archived from the original on December 2 ,
2017 .
</item 11>

<item 12>
Fortnite
Kotaku . Archived from the original on January 26 , 2018 . Retrieved January 26 , 2018 . Jump up ^ Hastings , Dan ( February 16 , 2018 ) . `` Could Fortnite 's
Save The World mode be next on Epic 's kill list ? '' . VG247 . Archived from the original on February 16 , 2018 . Retrieved February 16 , 2018 . Jump up ^
Winkie , Luke ( April 3 , 2018 ) . `` How Fortnite PvE fans feel about Battle Royale taking over the game they love '' . PC Gamer . Archived from the original
on April 3 , 2018 . Retrieved April 3 , 2018 . Jump up ^ Arini , Tini ( September 12 , 2012 ) . `` The Evolution Of Fortnite To Something Less Creepy '' .
Kotaku . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . ^ Jump up to : Good , Owen ( July 8 , 2014 ) .
</item 12>

<item 13>
Fortnite
They further opted for personal computer exclusivity to avoid the difficulty of having to go through console certification , and as they planned to be
constantly monitoring and tweaking the game , acting as a dungeon master , the personal computer approach would allow them to do this without restrictions
normally set by console manfuctures . Bleszinski later clarified that they would not rule out release on other platforms as they developed the title . Fortnite
cosplayers at Gamescom 2017 Fortnite 's development was spread among several of Epic 's satellite studios , and was also co-developed by the Polish studio
People Can Fly , which had worked with Epic previously on earlier games , and had been fully acquired by Epic sometime in 2012 . People Can Fly were briefly
renamed Epic Games Poland in 2013 as to align with Epic 's other studios . By March 2014 , there were about 90 developers working on the game . People Can Fly
later returned to being an independent studio and their own name in 2015 , but continued to help Epic with Fortnite 's development . During Fortnite 's
development , Epic had seen the game industry shifting to games as a service model .
</item 13>

<item 14>
Fortnite
Jump up ^ Phillips , Tom ( June 21 , 2017 ) . `` Gearbox to publish Epic 's Fortnite on disc '' . Eurogamer . Archived from the original on June 21 , 2017 .
Retrieved June 21 , 2017 . Jump up ^ Crecente , Brian ( January 15 , 2018 ) . `` ' Fortnite : Battle Royale ' : The Evolution of World 's Largest Battle Royale
Game '' . Glixel . Archived from the original on January 27 , 2018 . Retrieved January 26 , 2018 . Jump up ^ Makuch , Eddie ( January 17 , 2018 ) . `` Fortnite
's Huge Success Means Its Studio 's Other Game Might Not Live On '' . GameSpot . Archived from the original on January 27 , 2018 . Retrieved January 26 , 2018 .
Jump up ^ Schreier , Jason ( January 26 , 2018 ) . `` After Fortnite 's Massive Success , Epic Shuts Down Paragon '' . Kotaku .
</item 14>

<item 15>
Fortnite
Fortnite - wikipedia Fortnite Jump to : navigation , search For the battle royale version of the game , see Fortnite Battle Royale . Fortnite European box art
Developer ( s ) Epic Games People Can Fly Publisher ( s ) Epic Games Director ( s ) Darren Sugg Artist ( s ) Pete Ellis Composer ( s ) Rom Di Prisco Engine
Unreal Engine 4 Platform ( s ) Microsoft Windows macOS PlayStation 4 Xbox One iOS Release 2018 Genre ( s ) Survival Mode ( s ) Single - player , multiplayer
Fortnite is a co-op sandbox survival game developed by Epic Games and People Can Fly and published by Epic Games . The game was released as a paid - for early
access title for Microsoft Windows , macOS , PlayStation 4 and Xbox One on July 25 , 2017 , with a full free - to - play release expected in 2018 . The retail
versions of the game were published by Gearbox Publishing , while online distribution of the PC versions is handled by Epic 's launcher . Fortnite is set in
contemporary Earth , where the sudden appearance of a worldwide storm causes 98 % of the world 's population to disappear , and zombie - like creatures rise to
attack the remainder .
</item 15>

<item 16>
Fortnite
Fortnite was being developed alongside Paragon , which Epic announced on November 2015 . As Paragon seemed to take Epic 's focus , leaving little news about
Fortnite , CEO Tim Sweeney said in March 2016 that they were still committed to Fortnite once Paragon was launched and established , given that much of the work
on Fortnite would take time to get the right balance for gameplay . `` We figure we should start with one major successful launch and do one at a time .
Fortnite will be next . '' By June 2017 , Epic Games announced that Fortnite was now set for a 2018 release across Windows , macOS , and the PlayStation 4 and
Xbox One consoles . Leading up to this free - to - play release , the game was offered as a paid early access period starting on July 25 , 2017 for all
platforms ; players who pre-ordered Founder 's Packs were granted access to the game on July 21 . The lengthy period since the game 's alpha phases was ascribed
to developing Fortnite as a games - as - a-service model , according to creative lead Donald Mustard .
</item 16>

<item 17>
Fortnite
`` Why has Fortnite taken so long ? '' . PCGamesN . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Robinson , Martin
( August 11 , 2017 ) . `` The big Cliff Bleszinski interview '' . Eurogamer . Archived from the original on December 1 , 2017 . Retrieved November 29 , 2017 .
Jump up ^ Makuch , Eddie ( November 1 , 2013 ) . `` Epic on Fortnite release -- `` It wo n't be this year '' `` . GameSpot . Archived from the original on
December 1 , 2017 . Retrieved November 29 , 2017 . Jump up ^ Makuch , Eddie ( April 9 , 2014 ) . `` Gears of War dev 's PC - exclusive Fortnite has Diablo -
like looting '' . GameSpot . Archived from the original on July 29 , 2017 . Retrieved July 23 , 2017 .
</item 17>

<item 18>
Fortnite
`` Epic Games ' New Franchise FORTnITE Blends Survival Horror With Tower Defense Strategy '' . Forbes . Archived from the original on September 30 , 2017 .
Retrieved July 24 , 2017 . Jump up ^ Markovech , Sam ( June 8 , 2017 ) . `` Fortnite 's years of delays end with not - free - to - play version coming in July
'' . Ars Technica . Archived from the original on June 8 , 2017 . Retrieved June 8 , 2017 . ^ Jump up to : McWhertor , Michael ( March 26 , 2014 ) . `` What 's
the future of games at Epic Games ? '' . Polygon . Archived from the original on June 27 , 2017 . Retrieved June 9 , 2017 . Jump up ^ Schramm , Mike ( December
11 , 2011 ) . `` Cliff B talks Fortnite : ' There 's no dudebros in it ' '' . Engadget . Archived from the original on October 1 , 2017 .
</item 18>

<item 19>
Fortnite
While the game had been in a playable state for the two years before this , Epic wanted to be able to develop ongoing content to players to keep them interested
in the title , such as planning timed events with unique rewards , following in the approach used by games like League of Legends and Warframe . Since the game
had already been announced earlier in 2014 through Game Informer , Epic opted not to use their Electronic Entertainment Expo time or space in June 2017 to
re-announce the game , fearing that coverage of it would be lost in the deluge of other gaming news coming out of the event . Instead , the Epic marketing team
worked with Twitch and other game streamers to provide them early copies of the game to play and promote on their channels in the weeks leading up to their
target release date of July 25 , 2017 . However , a few weeks before this date , Epic recognized that the game was still not ready for release ; it was playable
but not content complete . Rather than prolonging it further , Epic decided to release the game into paid early access on July 25 , 2017 , which would also
allow them to get active feedback on the game as they progressed in development .
</item 19>

<item 20>
Fortnite
Development History Fortnite was first revealed at the 2011 Spike Video Game Awards ( VGA ) , with Epic 's former design director Cliff Bleszinski introducing a
trailer for the game . Donald Mustard , creative lead at Epic , said in 2017 that this announcement was `` three weeks after we came up with the idea , before
we even made the game '' . The title , which started out as an internal game jam project , represents a departure from the company 's previous work . As
Bleszinski explained during the Spike event , Epic wanted to `` switch things up a little bit and do something different and fun '' with Fortnite , describing
it as `` a world where you explore , you scavenge , you build and ultimately you survive . '' In an interview with Engadget , he also echoed these statements ,
claiming that the game would be different from the Gears of War series : `` There 's no dudebros in it ... Not that there 's anything wrong with that , right ?
But creatively for the team , Gears has been amazing for us . But it 's fun to kind of stretch our wings and do something that 's a little different from the
usual . ''
</item 20>
=== END ITEM id=ed5ee3c78fcb13a8 ===

=== ITEM id=a8e0f203af5b5979 ===
Gold sentences and facts:
Sentence 0: Stephen Lawrence "Steve" Winwood (born 12 May 1948) is an English musician whose genres include rock, blue-eyed soul, rhythm and blues, blues rock, pop rock, and jazz.
  Fact 0.0: Stephen Lawrence 'Steve' Winwood was born 12 May 1948.
  Fact 0.1: Steve Winwood is an English musician.
  Fact 0.2: Steve Winwood's genres include rock, blue-eyed soul, rhythm and blues, blues rock, pop rock, and jazz.
Sentence 1: Per "Pelle" Almqvist (born 29 May 1978), also known as Howlin' Pelle Almqvist, is a Swedish singer and songwriter.
  Fact 1.0: Per 'Pelle' Almqvist was born 29 May 1978.
  Fact 1.1: Per 'Pelle' Almqvist is also known as Howlin' Pelle Almqvist.
  Fact 1.2: Per 'Pelle' Almqvist is a Swedish singer and songwriter.

Retrieved items:
<item 1>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 1>

<item 2>
Steve Winwood (album)
Steve Winwood is the debut solo studio album by blue-eyed soulster Steve Winwood.

 It was released three years after the break-up of Traffic.

 Though the album sold moderately well in the USA, it was a commercial disappointment compared to Traffic's recent albums, peaking at number 22 on the
"Billboard" 200 album chart.

 In Winwood's home country the situation was reversed; while Traffic's recent albums had only been moderately successful in the UK, "Steve Winwood" reached
number 12 on The Official Charts.

 Island Records launched two singles from the album, "Hold On" and "Time Is Running Out", both of which failed to make the charts.
</item 2>

<item 3>
Revolutions – The Very Best of Steve Winwood
Revolutions – The Very Best of Steve Winwood is the sixth compilation album by Steve Winwood.

 The album includes music from Winwood's solo career, as well as groups with which he has performed, including The Spencer Davis Group, Traffic, and Blind
Faith.

 The CD was released as a box set and a single disc.

 As of October 2014, the box set is out of print (but can be purchased digitally), while the single disc is still available.

 The songs "The Finer Things" and "Roll With It" are exclusive to the single disc version and cannot be found on the box set.
</item 3>

<item 4>
Back in the High Life Again
"Back in the High Life Again" is a 1986 single written by Steve Winwood and Will Jennings and performed by Winwood.

 The single was included on his album "Back in the High Life" and included backing vocals by James Taylor as well as a prominent mandolin played by Winwood.

 "Back in the High Life Again" was Winwood's second number one on the Adult Contemporary chart.

 The single stayed at number one for three weeks and went to number 13 on the "Billboard" Hot 100.
</item 4>

<item 5>
The material profiles a diverse group of musicians, bands, producers and composers across rock, pop, punk and other genres. Highlights include Adele’s
breakthrough albums and Grammy wins; producer Paul Epworth’s awards and work with Adele; members and history of The Beautiful South, The Housemartins and Bloc
Party; and artists such as Mike Oldfield, Elton John, Richard Hawley and John Cooper Clarke. It also covers international acts, songwriting and production
teams, and ELP’s “
</item 5>

<item 6>
Winwood (album)
Winwood is the first compilation album of music featuring Steve Winwood.

 This two-record set was issued in 1971 by United Artists Records and features music which Winwood performed with The Spencer Davis Group, Powerhouse, Traffic
and Blind Faith.

 UA Records issued this album after Winwood's band Traffic left UA when their home label Island Records set up their own American operation.

 Issued without Winwood's authorization as catalogue number UAS-9950, it was taken off the market after legal action by Winwood and Island Records.

 It was then reissued with minor changes as catalogue number UAS-9964.

 Currently out of print, it was issued on CD by Universal Music of Japan for the Japanese market.
</item 6>

<item 7>
Vince Guaraldi
Vincent Anthony Guaraldi (July 17, 1928 – February 6, 1976), born Vincent Anthony Dellaglio, was an American jazz pianist noted for his innovative compositions
and arrangements and for composing music for animated television adaptations of the "Peanuts" comic strip, as well as his performances on piano as a member of
Cal Tjader's late 50s ensemble and his own solo career which included the radio hit "Cast Your Fate to the Wind".
</item 7>

<item 8>
Glen Matlock
Glen Matlock (born 27 August 1956) is an English musician best known for being the bass guitarist in the original line-up of the punk rock band the Sex Pistols.

 He is sometimes credited as a co-author on 10 of the 12 songs on "Never Mind the Bollocks, Here's the Sex Pistols", although he had left the band by the time
the record was released and the bass was played by Steve Jones.

 He also continues to make his own records and tour with various bands, including the Sex Pistols.
</item 8>

<item 9>
Steve Augeri is an American rock singer known for Tall Stories, Tyketto, and Journey. English multi-instrumentalist Steve Winwood performed with the Spencer
Davis Group, Traffic, and Blind Faith; his debut solo album reached UK No. 12, while two compilations document his work. His 1986 hit “Back in the High Life
Again” topped the US Adult Contemporary chart for three weeks. Pedal-steel guitarist Speedy West played with Jimmy Bryant and on recordings by Tennessee
</item 9>

<item 10>
Steve Alvord
Steven Lee Alvord (born October 2, 1964 in Bellingham, Washington) is a former professional American football defensive tackle and defensive end in the National
Football League and World League of American Football.

 In his four-year pro career he played for the St. Louis/Phoenix Cardinals of the NFL, and the Barcelona Dragons of the WLAF.

 Alvord played college football at Washington.

He has a cool daughter, happy birthday Katie.
</item 10>

<item 11>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 11>

<item 12>
Refugees of the Heart
Refugees of the Heart is the sixth solo studio album by Steve Winwood, released in 1990.

 The album contained the hit single, "One and Only Man", which topped the Mainstream Rock Tracks chart and saw the return of former Traffic bandmate Jim Capaldi
to Winwood's songwriting team.

 By coincidence, a Traffic reunion followed in 1994.

 Because of that collaboration, Winwood would not record another solo album until late 1997.

 Also "I Will Be Here" and "Another Deal Goes Down" were released as singles.

 Winwood stated about the closing track, “In The Light Of Day”: 'When Will and I wrote the song (.

.)

 it was our idea of what Nelson Mandela's dream was, while he was in prison.

 It was really just a fantasy of ours, but that’s what we based the song on.'
</item 12>

<item 13>
Steve Winwood
Stephen Lawrence "Steve" Winwood (born 12 May 1948) is an English musician whose genres include rock, blue-eyed soul, rhythm and blues, blues rock, pop rock,
and jazz.

 Though primarily a vocalist and keyboardist, Winwood also plays bass guitar, drums, acoustic and electric guitar, mandolin, violin, and other strings.
</item 13>

<item 14>
Paul Epworth
Paul Richard Epworth (born 25 July 1974 in Bishop's Stortford, Hertfordshire) is an English music producer, musician, and songwriter.

 His production and writing credits include Adele, Rihanna, and Maxïmo Park amongst many others.

 On 12 February 2012 at the 54th Grammy Awards, Epworth won four Grammy Awards for Producer of the Year, Album of the Year (Adele's "21"), and Song of the Year
and Record of the Year (for "Rolling in the Deep").

 He won the Academy Award for Best Original Song alongside Adele, for "Skyfall".

 His sister Mary Epworth is a singer and songwriter.

 He is a member of the Music Producers Guild.

 He also has a record label, Wolf Tone, whose artists include Glass Animals, Rosie Lowe and Plaitum.

 He has won 'Producer of the Year' at the BRIT Awards three times, the most recent in 2015.

 At the 59th Grammy Awards in 2017, Epworth won a Grammy for Album of the Year for his work on Adele's 25".
</item 14>

<item 15>
Steve Augeri
Steve Augeri (born January 30, 1959) is an American rock singer best known for his work with Tall Stories, Tyketto, and Journey.
</item 15>

<item 16>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 16>

<item 17>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 17>

<item 18>
25 or 6 to 4
"25 or 6 to 4" is a song written by the American musician Robert Lamm, one of the founding members of the rock/jazz fusion band Chicago.

 It was recorded in 1969 for their second album, "Chicago", with Peter Cetera on lead vocals.

 The album was released in January 1970 and the song was edited and released as a single in June of that same year, climbing to number four on the U.S.
"Billboard" Hot 100 chart and number seven on the UK Singles Chart.

 It was the band's first song to reach the top five in the U.S.

 This recording features an electric guitar solo using a wah-wah pedal by Chicago guitarist Terry Kath, and a lead vocal line in Aeolian mode.

 It has been included in numerous Chicago compilation albums.
</item 18>

<item 19>
George Thorogood
George Thorogood (born February 24, 1950) is an American musician, singer and songwriter from Wilmington, Delaware.

 His "high-energy boogie-blues" sound became a staple of 1980s rock radio, with hits like his original songs "Bad to the Bone" and "I Drink Alone".

 He has also helped popularize older songs by American icons, such as "Move It on Over", "Who Do You Love?

", and "House Rent Boogie/One Bourbon, One Scotch, One Beer", which became staples of classic rock radio.
</item 19>

<item 20>
Pelle Almqvist
Per "Pelle" Almqvist (born 29 May 1978), also known as Howlin' Pelle Almqvist, is a Swedish singer and songwriter.

 He is the lead singer of garage rock band The Hives.
</item 20>
=== END ITEM id=a8e0f203af5b5979 ===
