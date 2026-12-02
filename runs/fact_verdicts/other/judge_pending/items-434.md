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

=== ITEM id=e75c5152cf2a0351 ===
Gold sentences and facts:
Sentence 0: Martin Archer Flavin (November 2, 1883 – December 27, 1967) was an American playwright and novelist.
  Fact 0.0: Martin Archer Flavin was born on November 2, 1883.
  Fact 0.1: Martin Archer Flavin died on December 27, 1967.
  Fact 0.2: Martin Archer Flavin was an American playwright.
  Fact 0.3: Martin Archer Flavin was an American novelist.
Sentence 1: Peter Bradford Benchley (May 8, 1940 – February 11, 2006) was an American author and screenwriter.
  Fact 1.0: Peter Bradford Benchley was born on May 8, 1940.
  Fact 1.1: Peter Bradford Benchley died on February 11, 2006.
  Fact 1.2: Peter Bradford Benchley was an American author.
  Fact 1.3: Peter Bradford Benchley was an American screenwriter.

Retrieved items:
<item 1>
Rob Bottin
Robin R. Bottin (born April 1, 1959) is an American special make-up effects creator.

 Known for his collaborations with directors John Carpenter, Paul Verhoeven and David Fincher, Bottin worked with Carpenter on both "The Fog" and "The Thing",
with Verhoeven on "RoboCop", "Total Recall" and "Basic Instinct", and with Fincher on "Se7en" and "Fight Club".

 His other film credits include "Legend", "Innerspace" and "Fear and Loathing in Las Vegas".
</item 1>

<item 2>
Martin Flavin (politician)
Martin Flavin (1841– 30 December 1916) was an Irish nationalist politician, butter merchant and prominent businessman from Cork.

 He was a Member of Parliament (MP) from 1891 to 1892 .
</item 2>

<item 3>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 3>

<item 4>
William Flynn Martin
William Flynn Martin (born October 4, 1950) is an American energy economist, educator and international diplomat.

 Martin served as Special Assistant to President Reagan for National Security Affairs, Executive Secretary of the National Security Council in the West Wing of
the White House and Deputy Secretary of the Department of Energy during the Ronald Reagan administration.

 He was President of the Council of the University for Peace, appointed to the Council by Secretary General of the United Nations Kofi Annan and served as the
Executive Director of the Republican Platform Committee during the re-election bid of George H.W. Bush.

 He has held senior appointments and advisory positions under several Presidents including: Ronald Reagan, George H.W. Bush and George W. Bush.
</item 4>

<item 5>
Bill Barretta
William Paul "Bill" Barretta (born June 19, 1964) is an American puppeteer and producer who has been performing with The Muppets since 1991, when he puppeteered
the body of Sinclair family patriarch, Earl Sinclair on "Dinosaurs".

 He later developed several new characters on "Muppets Tonight", including Pepe the King Prawn, Johnny Fiama, Big Mean Carl and Bobo the Bear.

 Along with having his own Muppet characters, Barretta has taken over several of Jim Henson's roles, such as Dr. Teeth, Rowlf the Dog, Mahna Mahna and Swedish
Chef, and briefly took over Jerry Nelson's role of Lew Zealand.

 His film debut as a principal puppeteer was in 1996's "Muppet Treasure Island" as Clueless Morgan.

 In addition, Barretta has produced two of the Muppets' television films, "It's a Very Merry Muppet Christmas Movie" (2002) and "The Muppets' Wizard of Oz"
(2005).

 Barretta also provides additional voices on "Kim Possible".
</item 5>

<item 6>
Michael Breed
Michael S. Breed (born May 14, 1962, in Greenwich, Connecticut) is a professional golf instructor and television host.

 In 2003, he was selected as a Top 100 Instructor in America by "Golf Magazine", in 2011, he was voted one of the Top 50 Instructors in America by Golf Digest
(now 13th on this list, and #1 in the state of New York.)

, in 2012, Breed was chosen as the PGA's National Teacher of the Year.

 Prior to his time as a television host, Breed was the Head Golf Professional at Sunningdale Country Club for 12 years from 2001–2012, and the Head Golf
Professional at Birchwood Country Club, as well as the Assistant Professional at Deepdale Golf Club and Augusta National Golf Club.

 He has served on different boards for the Metropolitan PGA for over 10 years and has represented the PGA of America at the National Golf Day in Washington D.C.
since 2012.

 He is involved in charities such as The First Tee, Folds of Honor, Hope for the Warriors, Wounded Warriors Foundation and Salute Military Golf Association.
</item 6>

<item 7>
Peter Benchley
Peter Bradford Benchley (May 8, 1940 – February 11, 2006) was an American author and screenwriter.

 He is known for the bestselling novel "Jaws" and co-wrote its subsequent film adaptation with Carl Gottlieb.

 Several more of his works were also adapted for cinema, including "The Deep", "The Island", "Beast", and "White Shark".
</item 7>

<item 8>
From the Sea to the Land Beyond
From The Sea to the Land Beyond: Britain's Coast on Film is a documentary feature film directed by Penny Woolcock, with an original soundtrack by British
indie-rock band British Sea Power.

 The project was originally produced by Crossover and Sheffield Doc/Fest as part of The Space project from the BBC and the Arts Council England.

 The film was edited by Alex Fry.
</item 8>

<item 9>
Mark Benton
Mark Benton (born 16 November 1965) is an English actor, known for his roles as Eddie in "Early Doors", Howard in "Northern Lights" and Martin Pond in
"Barbara".

 Benton has also starred in BBC One drama, "Waterloo Road" as maths teacher, Daniel Chalk from 2011 to 2013 and again in 2014.
</item 9>

<item 10>
David Finnegan
David Ignatius Finnegan (January 28, 1941 – October 12, 2015) was an American attorney, talk show host, and politician.

 He was a partner at Finnegan, Underwood, Ryan & Tierney.
</item 10>

<item 11>
Aaron Barrett
Aaron Asher Barrett (born August 30, 1974) is the lead singer, lead guitarist, and primary songwriter of the American ska-punk band Reel Big Fish.

 Prior to forming Reel Big Fish, Barrett played trombone in another ska-punk act, The Scholars, along with future Reel Big Fish bandmates Scott Klopfenstein and
Grant Barry.
</item 11>

<item 12>
The entries profile actors, voice performers, puppeteers, composers, writers, and animation history. Ken Barrie voiced and sang for *Postman Pat*; Roger Kitter
played Captain Bertorelli in *’Allo ’Allo!* and scored a tennis-themed chart hit. Ralph Bakshi directed influential adult animations including *Fritz the Cat*,
*Heavy Traffic*, and *Fire and Ice*, plus live-action *Cool and the Crazy*. Other profiles include Disney composer Buddy Baker; Sc
</item 12>

<item 13>
Millard Webb
Millard Webb (6 December 1893 – 21 April 1935), was an American screenwriter and director.

 He directed 20 films between 1920 and 1933.

 His best-known film is the 1926 silent John Barrymore adventure "The Sea Beast" costarring Dolores Costello.

 Webb also directed the early sound Florenz Ziegfeld produced talkie "Glorifying the American Girl" released by Paramount in 1929.

 His active years were from 1916 to 1933.
</item 13>

<item 14>
Jerry Beck
Jerry Beck (born February 9, 1955 in New York City) is an American animation historian, author, blogger, and video producer.

 The author and/or editor of several books on classic American animation and classic characters, including "The 50 Greatest Cartoons" (1994), "The Animated
Movie Guide" (2005), "Not Just Cartoons: Nicktoons!"

 (2007), "The Flintstones: The Official Guide to the Cartoon Classic" (2011), "The Hanna-Barbera Treasury: Rare Art Mementos from Your Favorite Cartoon
Classics" (2007), "The SpongeBob SquarePants Experience: A Deep Dive into the World of Bikini Bottom" (2013), "Pink Panther: The Ultimate Guide" (2005), and
"Looney Tunes and Merrie Melodies: A Complete Illustrated Guide to the Warner Bros.

 Cartoons" (with Will Friedwald, 1989) alongside "The 100 Greatest Looney Tunes Cartoons" (2010).

 He is also an authority on the making of modern films, with his books detailing the art of "Mr.
</item 14>

<item 15>
The entries profile scholars, writers, artists, and literary groups. Wale Adebanwi became Oxford’s first Black African Rhodes Professor. Naturalist Witmer Stone
led major ornithological organizations, worked at Philadelphia’s Academy of Natural Sciences, and wrote landmark works on New Jersey plants and Cape May birds.
Oxford’s Inklings included Colin Hardie, Charles Leslie Wrenn, Adam Fox, and Roger Lancelyn Green; Bolton’s Eagle Street College celebrated Walt Whitman. Other
figures include R
</item 15>

<item 16>
Journey in the Dark
Journey in the Dark is a 1943 novel by Martin Flavin.

 It won both the 1943 Harper Prize and the 1944 Pulitzer Prize.
</item 16>

<item 17>
Martin Flavin
Martin Archer Flavin (November 2, 1883 – December 27, 1967) was an American playwright and novelist.
</item 17>

<item 18>
John Biddle (yachting cinematographer)
John Scott Biddle (1925–2008) was a foremost yachting cinematographer and lecturer, establishing a film-making career that spanned more than forty years.

 His films captured not only the technical aspects of sailing but also the human story in events as tranquil as a Nova Scotia cruise and as grand as the
America's Cup Races.
</item 18>

<item 19>
Amaruk Kayshapanta: Ecuadorian multidisciplinary artist, immigrant-rights advocate, and Andean cultural ambassador and philosopher. Lorin Thompson: muralist and
Ranger Rick creator. Ron Bechet: New Orleans painter and longtime art chair. Hagop Sandaldjian: Armenian-American musician and microminiature sculptor. Philippe
Perrin: French artist and photographer. Richard Renaldi: American portrait photographer and photobook creator. Laurent Manrique: French chef-restaurateur whose
Aqua earned
</item 19>

<item 20>
Danny Boyle
Danny Boyle (born 20 October 1956) is an English director, producer, screenwriter and theatre director, known for his work on films including "Shallow Grave",
"Trainspotting", "The Beach", "28 Days Later", "Sunshine", "Slumdog Millionaire", "127 Hours", and "Steve Jobs".

 His debut film "Shallow Grave" won the BAFTA Award for Best British Film.

 Boyle's 2008 film "Slumdog Millionaire" was nominated for ten Academy Awards and won eight, including the Academy Award for Best Director.

 He also won the Golden Globe and BAFTA Award for Best Director.

 Boyle was presented with the Extraordinary Contribution to Filmmaking Award at the 2008 Austin Film Festival, where he also introduced that year's AFF Audience
Award Winner "Slumdog Millionaire".
</item 20>
=== END ITEM id=e75c5152cf2a0351 ===

=== ITEM id=8efc944e7cb37823 ===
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
Jeep 's current product range consists solely of sport utility vehicles and off - road vehicles , but has also included pickup trucks in the past . Some of Jeep
's vehicles , such as the Grand Cherokee and the Wagoneer , reach into the luxury segment . Jeep sold 1.4 million SUVs globally in 2016 , up from 500,000 in
2008 , two - thirds of which in North America , and was Fiat - Chrysler 's best selling brand in the U.S. during the first half of 2017 . In the U.S. alone ,
over 2400 dealerships hold franchise rights to sell Jeep - branded vehicles , and if Jeep were spun off into a separate company , it is estimated to be worth
between $22 and $33.5 billion -- slightly more than all of FCA ( US ) . Prior to 1940 the term `` jeep '' had been used as U.S.
</item 1>

<item 2>
Jeep
Jeep - wikipedia Jeep Jump to : navigation , search This article is about the U.S. motor manufacturing company . For the original World War II Jeep , see Willys
MB . For other uses , see Jeep ( disambiguation ) . Jeep Type Division Industry Automotive Founded 1943 trademark application 1945 first civilian Jeep launched
Headquarters Toledo , Ohio , U.S. Area served Worldwide Key people Michael Manley ( CEO of Jeep division ) Sergio Marchionne ( CEO of FCA US LLC ) Products
Sport utility vehicles Luxury vehicles Owner Fiat Chrysler Automobiles Parent Willys - Overland ( 1943 - 1953 ) Kaiser - Jeep ( 1953 - 1970 ) American Motors
Corporation ( 1970 - 1986 ) Chrysler ( 1987 - present ) Website jeep.com Jeep is a brand of American automobiles that is a division of FCA US LLC ( formerly
Chrysler Group , LLC ) , a wholly owned subsidiary of Fiat Chrysler Automobiles . Jeep has been a part of Chrysler since 1987 , when Chrysler acquired the Jeep
brand , along with remaining assets , from its previous owner : American Motors Corporation ( AMC ) .
</item 2>

<item 3>
Jeep
Jeep Ecco 1997 Jeep Cherokee Casablanca : A special edition of Cherokee , never produced 1997 Jeep Wrangler Ultimate Rescue : A tuned version of a regular TJ
Wrangler developed for SEMA show 1997 Fender Jeep Wrangler 1997 Jeep Dakar : A fused version of a XJ Cherokee and TJ Wrangler 1997 Jeep Icon : A design study
for the next - generation Wrangler 1999 Jeep Commander : methanol fuel cell drive train with electric motors 1999 Jeep Journey 1999 Jeep Jeepster Concept 2000
Jeep Cherokee Total Exposure 2000 Jeep Varsity : Subsequently , put into production as the Compass 2000 Jeep Commander Concept : Subsequently ,
</item 3>

<item 4>
Jeep
TJL : Compact pickup truck , 2 - door version ; Produced by AAV . JL : Short ( 2 - door ) and long ( 4 - door ) wheelbase SUV ; in production since November
2017 Jeep Grand Cherokee : Mid-size sport utility vehicle Jeep Compass : Compact sport utility vehicle Jeep Cherokee KL : Mid-size sport utility vehicle Future
models Jeep Wagoneer / Grand Wagoneer : Full - Size SUVs expected for 2021 . Jeeps built outside the U.S.A. The Troller T4 Mahindra & Mahindra Limited Indian
Jeep Jeeps have been built and / or assembled around the world by various companies . Argentina -- IKA Jeeps 1956 -- current ; now owned by Chrysler Australia
-- Willys Motors Australia -- 1940s -- 1980s Brazil -- Willys Overland do Brasil , purchased by Ford to become Ford do Brasil -- 1957 -- 1985 built the Jeep
Rural from 1960 -- 1977 , and the Troller T4 is a fiberglass bodied Jeep version built in Brazil . Troller was purchased by Ford do Brasil in 2007 .
</item 4>

<item 5>
Jeep
2 - door version ; produced by AEV with the Jeep logo . 2007 -- 2018 Wrangler JK 2007 -- 2009 JK Rubicon , Sahara , X 2010 JK Rubicon , Sahara , Mountain ,
Islander , and Sport Editions 2011 70th Anniversary , Call of Duty : Black Ops , Mojave , and Oscar Mike Military ( 200 made ) Editions 2011 JK - 8 Independence
-- a MOPAR JK pick - up conversion kit , mirroring the 1980s CJ - 8 Scrambler pick - up 2013 Rubicon 10th Anniversary Edition 2013 - 2017 Brute Double Cab :
Pickup truck , 4 - door version , produced by American Expedition Vehicles 2014 Willys Wheeler Edition 2017 -- Jeep Wrangler JL Grand Cherokee Main article :
Jeep Grand Cherokee 1st generation Grand Cherokee ZJ . 2008 - 2010 WK Grand Cherokee .
</item 5>

<item 6>
Jeep
Please consider summarizing the material while citing sources as needed . ( December 2017 ) Main article : List of Jeep vehicles Jeep CJ Main article : Jeep CJ
( Civilian Jeep ) 1982 Jeep Scrambler The CJ ( for `` Civilian Jeep '' ) series were literally the first `` Jeep '' branded vehicles produced for the civilian
public , beginning in 1945 with the CJ - 2A , followed by the CJ - 3A in 1949 and the CJ - 3B in 1953 . These early Jeeps are commonly referred to as ``
flatfenders '' because their front fenders were flat and rectangular across , like on their military forebears , the Willys MB and identical Ford GPW models .
The CJ - 4 exists only as a 1951 prototype , and is the `` missing link '' between the flat - fendered CJ - 2A and CJ - 3B and the round - fendered CJ - 5 first
introduced in 1955 .
</item 6>

<item 7>
Jeep
With its solid axles and open top , the Wrangler has been called the Jeep model that is as central to the brand 's identity as the rear - engined 911 is to
Porsche . At least two Jeep models ( the CJ - 5 and the SJ Wagoneer ) enjoyed extraordinary three - decade production runs of a single body generation . Jeeps
have since the war inspired a number of other light utility vehicles , such as the Land Rover . Many Jeep variants serving similar military and civilian roles
have since been designed in other nations . In lowercase the term `` jeep '' continues to be used as a generic term for vehicles inspired by the Jeep that are
suitable for use on rough terrain . Contents ( hide ) 1 World War II Jeeps 1.1 Development -- 1 . Bantam Reconnaissance Car 1.2 Development -- 2 . Enter Willys
and Ford 1.3 Full production -- Willys MB and Ford GPW 2 Post-war military Jeeps 2.1 CJ - V35 / U 2.2 M715 3 Jeep etymology 4 Brand , trademarks and image 4.1
Off - road abilities 5 Company history and ownership 5.
</item 7>

<item 8>
Jeep
trademarks and image 4.1 Off - road abilities 5 Company history and ownership 5.1 Ownership chronology 6 Military Jeeps model list 7 Civilian Jeeps model list
7.1 Jeep CJ 7.2 Willys Jeep Station Wagon and Truck 7.3 Willys / Jeep Jeepster & ( Jeepster ) Commando 7.4 Jeep Forward Control 7.5 Jeep DJ and Fleetvan 7.6 SJ
Wagoneer , Cherokee and pickups 7.7 Jeep Cherokee ( XJ ) and Comanche 7.8 Jeep Wrangler 7.9 Grand Cherokee 7.10 Jeep Liberty / Cherokee 7.11 Jeep Commander 7.12
Jeep Compass and Patriot platform 7.13 Concepts and prototypes 8 Current models 9 Future models 10 Jeeps built outside the USA 11 Jeep apparel and sponsorships
12 See also 13 References 14 External links World War II Jeeps Main article : Willys MB Bantam BRC 40 Ford Pygmy Dashboard of World War II era jeep . Jeep with
50 cal . Browning machine gun Development -- 1 .
</item 8>

<item 9>
Jeep
5 Main articles : Jeep Cherokee ( XJ ) and Jeep Comanche 1984 -- 2001 XJ Cherokee 1984 -- 1990 XJ Wagoneer 1984 -- 1985 Broughwood 1984 -- 1990 Limited 1986 --
1992 Jeep Comanche ( MJ ) Jeep Wrangler 1989 Jeep Wrangler YJ Islander 1997 Jeep Wrangler TJ 2016 Jeep Wrangler JK Unlimited ( MIAS ' 16 ) Jeep Wrangler Main
article : Jeep Wrangler 1987 -- 1995 Jeep Wrangler YJ 1991 -- 1993 Renegade 1988 -- 1995 Wrangler Long -- Venezuela 1995 Wrangler Rio Grande 1997 -- 2006
Wrangler TJ 2002 TJ Se , X , Sport , Sahara models 2003 TJ Rubicon , Rubicon Tomb Raider Edition , Sahara , Sport , X , Se models , Freedom Edition 2004 -- 2006
TJ Long Wheel Base ( LJ ) Unlimited ( 15 '' Longer than a standard TJ ) Rubicon , Sport , X , Se models 2004 -- 2005 Willys Edition ( 2004 -- 1997 made ,
</item 9>

<item 10>
Jeep
Prior to 1940 the term `` jeep '' had been used as U.S. Army slang for new recruits or vehicles , but the World War II `` jeep '' that went into production in
1941 specifically tied the name to this light military 4x4 , arguably making them the oldest four - wheel drive mass - production vehicles now known as SUVs .
The Jeep became the primary light 4 - wheel - drive vehicle of the United States Army and the Allies during World War II , as well as the postwar period . The
term became common worldwide in the wake of the war . Doug Stewart noted : `` The spartan , cramped , and unstintingly functional jeep became the ubiquitous
World War II four - wheeled personification of Yankee ingenuity and cocky , can - do determination . '' The Jeep marque has been headquartered in Toledo , Ohio
, ever since Willys - Overland launched production of the first CJ or Civilian Jeep branded models there in 1945 . Its replacement , the conceptually consistent
Jeep Wrangler series , remains in production since 1986 .
</item 10>

<item 11>
Jeep
1945 -- 1970s -- next '' Type 1940s 1950s 1960s 1970s 5 6 7 8 9 0 5 6 7 8 9 0 5 6 7 8 9 0 5 6 7 8 9 Traditional CJ - 2A CJ - 3A CJ - 5 CJ - 3B CJ - 7 CJ - 6
Dispatcher DJ - 3A DJ - 5 / 6 AM General Compact SUV Jeepster ( VJ ) Jeepster Commando Commando SUV Willys Jeep Station Wagon Cherokee ( SJ ) Wagoneer ( SJ )
Compact pickup Jeepster Commando Commando Full - size pickup Willys Jeep Truck Gladiator J - Series Truck Forward Control Van FJ - 3 / 3A FJ - 6 / 6A ``
previous -- Jeep road vehicle timeline , 1980s -- present Type 1980s 1990s 2000s 2010s 0 5 6 7 8 9 0 5 6 7 8 9 0 5 6 7
</item 11>

<item 12>
Jeep
While Jeeps have been built in India under licence by Mahindra & Mahindra since the 1960s , Jeep has entered the Indian market directly in 2016 , starting with
release of the Wrangler and Grand Cherokee in the country . Ownership chronology 1944 -- 1953 : Willys - Overland 1953 -- 1964 : Kaiser Jeep ( calling
themselves `` Willys Motors '' ) 1964 -- 1970 : Kaiser Jeep 1970 -- 1987 : AMC ( w / Renault controlling production in 1986 ) 1987 -- 1998 : Chrysler 1998 --
2007 : Daimler Chrysler AG 2007 -- 2009 : Chrysler LLC 2009 -- 2013 : Chrysler Group LLC - Fiat Group Automobiles 2014 -- present : Fiat Chrysler Automobiles
Military Jeeps model list This is a list of military light utility vehicles , made under the Jeep brand , by the Jeep company , or its corporate forebears ,
beginning with Willys - Overland , the first company to officially market `` Jeep '' branded cars and light trucks . For a full list of U.S.
</item 12>

<item 13>
Jeep
( prototype ) 1963 Jeep XM - 200 : J200 based concept for developing a low - cost vehicle for third - world countries 1965 Jeep / Renault Model H : A light 4x4
prototype based on the Renault 16 1966 FWD Concept Jeepvair : Similar to the Model H but with a Chevrolet Corvair powertrain 1970 XJ001 1970 XJ002 1971 Jeep
Cowboy : A design study using AMC 's `` compact '' automobile platform 1977 Jeep II 1979 Jeep Jeepster II 1986 Cherokee Targa : A two - door Cherokee
convertible ( later revised as Jeep Freedom show car ) 1987 Comanche Thunderchief : This vehicle was put into production later as the Comanche Eliminator 1989
Jeep Concept 1 : Evolved into the ZJ Grand Cherokee 1989 Jeep Rubicon Wrangler : This vehicle was later put in production 1990 Jeep JJ : Essentially what would
later be called the Icon 1990 Jeep Freedom : A revised Cherokee Targa 1991 Jeep Wagoneer 2000 : A large design concept 1993 Jeep Ecco 1997 Jeep Cherokee
Casablanca : A special edition of Cherokee ,
</item 13>

<item 14>
Jeep
Segar , as early as mid-March 1936 . Eugene the Jeep was Popeye 's `` jungle pet '' and was `` small , able to move between dimensions and could solve seemingly
impossible problems . '' The word `` jeep '' however , was used as early as World War I , as US Army slang for new uninitiated recruits , or by mechanics to
refer to new unproven vehicles . In 1937 , tractors which were supplied by Minneapolis Moline to the US Army were called jeeps . A precursor of the Boeing B -
17 Flying Fortress was also referred to as the jeep . Words of the Fighting Forces by Clinton A. Sanders , a dictionary of military slang , published in 1942 ,
in the library at The Pentagon gives this definition : Jeep : A four - wheel drive vehicle of one - half - to one - and - one - half - ton capacity for
reconnaissance or other army duty . A term applied to the bantam - cars , and occasionally to other motor vehicles ( U.S.A. ) in the Air Corps , the Link
Trainer ; in the armored forces , the 1⁄2 - ton command vehicle .
</item 14>

<item 15>
Jeep
Its production coincided with consumers moving to the suburbs . Willys / Jeep Jeepster & ( Jeepster ) commando Main articles : Willys / Jeep Jeepster and
Jeepster Commando The 1948 introduced Jeepster was directly based on the rear - wheel - drive Jeep Station Wagon chassis , and shared many of the same parts .
1948 -- 1950 Willys VJ Jeepster 1948 -- 1949 VJ2 Jeepster 1949 -- 1951 VJ3 Jeepster ( Jeepster ) Commando 1966 -- 1971 C101 -- Jeepster Commando Hurst Jeepster
( only 100 produced ) Hurst Half Cab Revival Jeepster Commando convertible open body roadster 1972 -- 1973 C104 -- Jeep Commando Commando Half Cab Jeep Forward
Control Main article : Jeep Forward Control The 1956 -- 1965 Jeep Forward Control was built in both civilian and military models .
</item 15>

<item 16>
Jeep
1944 -- 1945 CJ - 2 1945 -- 1949 CJ - 2A 1949 -- 1953 CJ - 3 A 1953 -- 1968 CJ - 3B 1954 -- 1983 CJ - 5 1955 -- 1975 CJ - 6 1964 -- 1967 CJ - 5A / CJ - 6A
Tuxedo Park 1976 -- 1986 CJ - 7 1981 -- 1985 CJ - 8 Scrambler 1981 -- 1985 CJ - 10 Willys Jeep Station Wagon and Truck The 1946 -- 1965 Willys Jeep Station
Wagon and the 1947 -- 1965 Willys Jeep Truck shared much in terms of styling and engineering . With over 300,000 wagons and its variants built in the U.S. , it
was one of Willys ' most successful post-World War II models . Its production coincided with consumers moving to the suburbs .
</item 16>

<item 17>
Jeep
windowless hardtop 2014 Jeep Wrangler Level Red 2014 Jeep Cherokee Dakar 2014 Jeep Wrangler MOJO 2015 Jeep Chief 2015 Jeep Wrangler Africa 2015 Jeep Wrangler
Red Rock Responder 2015 Jeep Staff Car : a tribute to Jeep 's military history starting with WWII Current models The Jeep brand currently produces five models ,
but 8 vehicles are under the brand name or use the Jeep logo : Jeep Renegade BU : Subcompact Sport Utility Vehicle Jeep Wrangler JK : Standard wheelbase Compact
Sport utility vehicle , 2 - door version JK Unlimited : Long wheelbase Mid-Size sport utility vehicle , 4 - door version J8 : Mid-Size military sport utility
vehicle ; Produced by AIL , AAV , and AEV . TJL : Compact pickup truck , 2 - door version ; Produced by AAV .
</item 17>

<item 18>
Jeep
Please consider summarizing the material while citing sources as needed . ( April 2018 ) 1944 CJ - 1 prototype 1949 Alcoa Aluminum - bodied Jeepster Coupe (
prototype ) 1949 / 1950 X-98 prototype ; with flat fenders , but a rounded hood and grille like the CJ - 5 , it may have been the first F - head - powered Jeep
1950 CJ - 4 prototype 1950 CJ - 4 M prototype 1950 CJ - 4 MA prototype 1952 CJ Coiler : experimental design for an all independent suspension , with portal -
hub swing - axles and coil - springs 1958 DJ - 3A Pickup : Prototype pickup truck version of the DJ - 3A 1958 Jeep Creep : prototype utility vehicle ; several
versions built for tests , including a Postal rig and an aircraft tug 1959 Jeep J - 100 Malibu and Berkeley : Later developed into the Wagoneer 1960 Jeep Wide -
Trac : Concept for developing a low - cost vehicle for third - world countries 1962 The Brazilian Jeepster ( prototype ) 1963 Jeep XM - 200 : J200 based concept
for developing a
</item 18>

<item 19>
Jeep
Good suspension articulation keeps all four wheels in contact with the ground and maintains traction . Useful features of the smaller Jeeps are their short
wheelbases , narrow frames , and ample approach , breakover , and departure angles , allowing them to fit into places where full - size four - wheel drives have
difficulty . Company History and ownership After the war , Willys did not resume production of its passenger - car models , choosing instead to concentrate on
Jeeps and Jeep - branded vehicles , launching the Jeep Station Wagon in 1946 , the Jeep Truck in 1947 , and the Jeepster in 1948 . An attempt to re-enter the
passenger - car market in 1952 with the Willys Aero sedan proved unsuccessful , and ended with the company 's acquisition by Kaiser Motors in 1953 , for $60
million . Kaiser initially called the merged company `` Willys Motors '' , but renamed itself Kaiser - Jeep in 1963 . By the end of 1955 , Kaiser - Frazer had
dropped the Willys Aero , as well as its own passenger cars to sell Jeeps exclusively . American Motors Corporation ( AMC ) in turn purchased Kaiser 's money -
losing Jeep operations in 1970 .
</item 19>

<item 20>
Jeep
Also referred to as `` any small plane , helicopter , or gadget . '' This definition is supported by the use of the term `` jeep carrier '' to refer to the Navy
's small escort carriers . Early in 1941 , Willys - Overland demonstrated the vehicle 's off - road capability by having it drive up the steps of the United
States Capitol , driven by Willys test driver Irving `` Red '' Hausmann , who had recently heard soldiers at Fort Holabird calling it a `` jeep . '' When asked
by syndicated columnist Katharine Hillyer for the Washington Daily News ( or by a bystander , according to another account ) what it was called , Hausmann
answered , `` It 's a jeep . '' Katharine Hillyer 's article was published nationally on February 19 , 1941 , and included a picture of the vehicle with the
caption : LAWMAKERS TAKE A RIDE - With Senator Meade , of New York , at the wheel , and Representative Thomas , of New Jersey , sitting beside him , one of the
Army 's new scout cars , known as `` jeeps '' or `` quads '' , climbs up the Capitol steps in a demonstration yesterday .
</item 20>
=== END ITEM id=8efc944e7cb37823 ===

=== ITEM id=ed8359315b630f2a ===
Gold sentences and facts:
Sentence 0: ( hide ) Climate data for The South Pole Month Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8 ( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( − 14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( − 33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9 ( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8 ( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1 ( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.9 ( − 74 ) − 71.1 ( − 96 ) − 75.0 ( − 103 ) − 78.3 ( − 108.9 ) − 82.8 ( − 117 ) − 80.6 ( − 113.1 ) − 79.3 ( − 110.7 ) − 79.4 ( − 110.9 ) − 72.0 ( − 97.6 ) − 55.0 ( − 67 ) − 41.1 ( − 42 ) − 82.8 ( − 117 ) Average precipitation mm ( inches ) 0.3 ( 0.012 ) 0.6 ( 0.024 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) Trace Trace 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.3 ( 0.012 ) 2.3 ( 0.091 ) Average precipitation days ( ≥ 0.1 mm ) 0.2 0.3 0.2 0.0 0.2 0.1 0.0 0.0 0.1 0.1 0.1 0.3 1.6 Average snowy days 22.0 19.6 13.6 11.4 17.2 17.3 18.2 17.5 11.7 16.7 16.9 20.6 203.0 Mean monthly sunshine hours 406.1 497.2 195.3 0.0 0.0 0.0 0.0 0.0 34.1 390.6 558.0 616.9 2,698.2 Mean daily sunshine hours 13.1 17.6 6.3 0.0 0.0 0.0 0.0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst ( precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 )
  Fact 0.0: The climate data table is for The South Pole.
  Fact 0.1: The record high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -14.4 (6.1) in January, -20.6 (-5.1) in February, -26.7 (-16.1) in March, -27.8 (-18) in April, -25.1 (-13.2) in May, -28.8 (-19.8) in June, -33.9 (-29) in July, -32.8 (-27) in August, -29.3 (-20.7) in September, -25.1 (-13.2) in October, -18.9 (-2) in November and -12.3 (9.9) in December.
  Fact 0.2: The record high temperature for the year at The South Pole is -12.3 (9.9) degrees Celsius (Fahrenheit).
  Fact 0.3: The average high temperatures at The South Pole in degrees Celsius (Fahrenheit) are -26.0 (-14.8) in January, -37.9 (-36.2) in February, -49.6 (-57.3) in March, -53.0 (-63.4) in April, -53.6 (-64.5) in May, -54.5 (-66.1) in June, -55.2 (-67.4) in July, -54.9 (-66.8) in August, -54.4 (-65.9) in September, -48.4 (-55.1) in October, -36.2 (-33.2) in November and -26.3 (-15.3) in December.
  Fact 0.4: The average high temperature for the year at The South Pole is -45.8 (-50.4) degrees Celsius (Fahrenheit).
  Fact 0.5: The daily mean temperatures at The South Pole in degrees Celsius (Fahrenheit) are -28.4 (-19.1) in January, -40.9 (-41.6) in February, -53.7 (-64.7) in March, -57.8 (-72) in April, -58.0 (-72.4) in May, -58.9 (-74) in June, -59.8 (-75.6) in July, -59.7 (-75.5) in August, -59.1 (-74.4) in September, -51.6 (-60.9) in October, -38.2 (-36.8) in November and -28.0 (-18.4) in December.
  Fact 0.6: The daily mean temperature for the year at The South Pole is -49.5 (-57.1) degrees Celsius (Fahrenheit).
  Fact 0.7: The average low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -29.6 (-21.3) in January, -43.1 (-45.6) in February, -56.8 (-70.2) in March, -60.9 (-77.6) in April, -61.5 (-78.7) in May, -62.8 (-81) in June, -63.4 (-82.1) in July, -63.2 (-81.8) in August, -61.7 (-79.1) in September, -54.3 (-65.7) in October, -40.1 (-40.2) in November and -29.1 (-20.4) in December.
  Fact 0.8: The average low temperature for the year at The South Pole is -52.2 (-62) degrees Celsius (Fahrenheit).
  Fact 0.9: The record low temperatures at The South Pole in degrees Celsius (Fahrenheit) are -41.1 (-42) in January, -58.9 (-74) in February, -71.1 (-96) in March, -75.0 (-103) in April, -78.3 (-108.9) in May, -82.8 (-117) in June, -80.6 (-113.1) in July, -79.3 (-110.7) in August, -79.4 (-110.9) in September, -72.0 (-97.6) in October, -55.0 (-67) in November and -41.1 (-42) in December.
  Fact 0.10: The record low temperature for the year at The South Pole is -82.8 (-117) degrees Celsius (Fahrenheit).
  Fact 0.11: The average precipitation at The South Pole in millimeters (inches) is 0.3 (0.012) in January, 0.6 (0.024) in February, 0.2 (0.008) in March, 0.1 (0.004) in April, 0.2 (0.008) in May, 0.1 (0.004) in June, Trace in July, Trace in August, 0.1 (0.004) in September, 0.1 (0.004) in October, 0.1 (0.004) in November and 0.3 (0.012) in December.
  Fact 0.12: The average precipitation for the year at The South Pole is 2.3 (0.091) millimeters (inches).
  Fact 0.13: The average number of days with precipitation of at least 0.1 mm at The South Pole is 0.2 in January, 0.3 in February, 0.2 in March, 0.0 in April, 0.2 in May, 0.1 in June, 0.0 in July, 0.0 in August, 0.1 in September, 0.1 in October, 0.1 in November and 0.3 in December.
  Fact 0.14: The average number of days with precipitation of at least 0.1 mm at The South Pole is 1.6 for the year.
  Fact 0.15: The average number of snowy days at The South Pole is 22.0 in January, 19.6 in February, 13.6 in March, 11.4 in April, 17.2 in May, 17.3 in June, 18.2 in July, 17.5 in August, 11.7 in September, 16.7 in October, 16.9 in November and 20.6 in December.
  Fact 0.16: The average number of snowy days at The South Pole is 203.0 for the year.
  Fact 0.17: The mean monthly sunshine hours at The South Pole are 406.1 in January, 497.2 in February, 195.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 34.1 in September, 390.6 in October, 558.0 in November and 616.9 in December.
  Fact 0.18: The mean monthly sunshine hours at The South Pole total 2,698.2 for the year.
  Fact 0.19: The mean daily sunshine hours at The South Pole are 13.1 in January, 17.6 in February, 6.3 in March, 0.0 in April, 0.0 in May, 0.0 in June, 0.0 in July, 0.0 in August, 1.1 in September, 12.6 in October, 18.6 in November and 19.9 in December.
  Fact 0.20: The mean daily sunshine hours at The South Pole are 7.4 for the year.
  Fact 0.21: Source 1 for the data is Pogoda.ru.net, for temperatures from 1981 to 2010 and extremes from 1957 to present.
  Fact 0.22: Source 2 for the data is Deutscher Wetterdienst, for precipitation from 1957 to 1988 and sun from 1978 to 1993.
  Fact 0.23: Source 2 also includes NOAA, for snowy days data from 1961 to 1988.

Retrieved items:
<item 1>
South Pole
0 0.0 1.1 12.6 18.6 19.9 7.4 Source # 1 : Pogoda.ru.net ( temperatures , 1981 -- 2010 , extremes 1957 -- present ) Source # 2 : Deutscher Wetterdienst (
precipitation 1957 -- 1988 and sun 1978 -- 1993 ) , NOAA ( snowy days data , 1961 -- 1988 ) Time ( edit ) In most places on Earth , local time is determined by
longitude , such that the time of day is more - or-less synchronised to the position of the sun in the sky ( for example , at midday the sun is roughly at its
highest ) . This line of reasoning fails at the South Pole , where the sun rises and sets only once per year , and all lines of longitude , and hence all time
zones , converge . There is no a priori reason for placing the South Pole in any particular time zone , but as a matter of practical convenience the Amundsen --
Scott South Pole Station keeps New Zealand Time ( UTC + 12 ) .
</item 1>

<item 2>
North Pole
However , a freak storm caused the temperature to reach 0.7 ° C ( 33 ° F ) for a time at a World Meteorological Organization buoy , located at 87.45 ° N , on
December 30 , 2015 . It was estimated that the temperature at the North Pole was between 30 and 35 ° F ( − 1 and 2 ° C ) during the storm . Summer temperatures
( June , July , and August ) average around the freezing point ( 0 ° C ( 32 ° F ) ) . The highest temperature yet recorded is 13 ° C ( 55 ° F ) , much warmer
than the South Pole 's record high of only − 12.3 ° C ( 9.9 ° F ) . A similar spike in temperatures occurred on November 15 , 2016 when temperatures hit
freezing . Yet again , February of 2018 featured a storm so powerful that temperatures at Cape Morris Jesup , the world northermost weather station in Greenland
, reached 6.1 ° C ( 43 ° F ) and spent 24 straight hours above freezing .
</item 2>

<item 3>
South Pole
2 ) − 49.6 ( − 57.3 ) − 53.0 ( − 63.4 ) − 53.6 ( − 64.5 ) − 54.5 ( − 66.1 ) − 55.2 ( − 67.4 ) − 54.9 ( − 66.8 ) − 54.4 ( − 65.9 ) − 48.4 ( − 55.1 ) − 36.2 ( −
33.2 ) − 26.3 ( − 15.3 ) − 45.8 ( − 50.4 ) Daily mean ° C ( ° F ) − 28.4 ( − 19.1 ) − 40.9 ( − 41.6 ) − 53.7 ( − 64.7 ) − 57.8 ( − 72 ) − 58.0 ( − 72.4 ) − 58.9
( − 74 ) − 59.8 ( − 75.6 ) − 59.7 ( − 75.5 ) − 59.1 ( − 74.4 ) − 51.
</item 3>

<item 4>
South Pole
1 ( − 42 ) − 58.9 ( − 74 ) − 71.1 ( − 96 ) − 75.0 ( − 103 ) − 78.3 ( − 108.9 ) − 82.8 ( − 117 ) − 80.6 ( − 113.1 ) − 79.3 ( − 110.7 ) − 79.4 ( − 110.9 ) − 72.0
( − 97.6 ) − 55.0 ( − 67 ) − 41.1 ( − 42 ) − 82.8 ( − 117 ) Average precipitation mm ( inches ) 0.3 ( 0.012 ) 0.6 ( 0.024 ) 0.2 ( 0.008 ) 0.1 ( 0.004 ) 0.2 (
0.008 ) 0.1 ( 0.004 ) Trace Trace 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.1 ( 0.004 ) 0.3 ( 0.012 ) 2.3 ( 0.
</item 4>

<item 5>
South Pole
More recent buildings are raised on stilts so that the snow does not build up against the sides of them . ( hide ) Climate data for The South Pole Month Jan Feb
Mar Apr May Jun Jul Aug Sep Oct Nov Dec Year Record high ° C ( ° F ) − 14.4 ( 6.1 ) − 20.6 ( − 5.1 ) − 26.7 ( − 16.1 ) − 27.8 ( − 18 ) − 25.1 ( − 13.2 ) − 28.8
( − 19.8 ) − 33.9 ( − 29 ) − 32.8 ( − 27 ) − 29.3 ( − 20.7 ) − 25.1 ( − 13.2 ) − 18.9 ( − 2 ) − 12.3 ( 9.9 ) − 12.3 ( 9.9 ) Average high ° C ( ° F ) − 26.0 ( −
14.8 ) − 37.9 ( − 36.2 ) − 49.6 ( − 57.3 ) − 53.
</item 5>

<item 6>
South Pole
However , it is always low in the sky , reaching a maximum of 23.5 ° in December . Much of the sunlight that does reach the surface is reflected by the white
snow . This lack of warmth from the sun , combined with the high altitude ( about 2,800 metres ( 9,200 ft ) ) , means that the South Pole has one of the coldest
climates on Earth ( though it is not quite the coldest ; that record goes to the region in the vicinity of the Vostok Station , also in Antarctica , which lies
at a higher elevation ) . Temperatures at the South Pole are much lower than at the North Pole , primarily because the South Pole is located at altitude in the
middle of a continental land mass , while the North Pole is at sea level in the middle of an ocean , which acts as a reservoir of heat . The South Pole is at an
altitude of 9,300 feet ( 2,800 m ) but feels like 11,000 feet ( 3,400 m ). . Centrifugal force from the spin of the planet pulls the atmosphere toward the
equator .
</item 6>

<item 7>
South Pole
The geographic coordinates of the South Pole are usually given simply as 90 ° S , since its longitude is geometrically undefined and irrelevant . When a
longitude is desired , it may be given as 0 ° . At the South Pole , all directions face north . For this reason , directions at the Pole are given relative to
`` grid north '' , which points northwards along the prime meridian . Along tight latitude circles , clockwise is east , and counterclockwise is west , opposite
to the North Pole . The Geographic South Pole is located on the continent of Antarctica ( although this has not been the case for all of Earth 's history
because of continental drift ) . It sits atop a featureless , barren , windswept and icy plateau at an altitude of 2,835 metres ( 9,301 ft ) above sea level ,
and is located about 1,300 km ( 800 mi ) from the nearest open sea at Bay of Whales . The ice is estimated to be about 2,700 metres ( 9,000 ft ) thick at the
Pole , so the land surface under the ice sheet is actually near sea level .
</item 7>

<item 8>
South Pole
5 ) − 59.1 ( − 74.4 ) − 51.6 ( − 60.9 ) − 38.2 ( − 36.8 ) − 28.0 ( − 18.4 ) − 49.5 ( − 57.1 ) Average low ° C ( ° F ) − 29.6 ( − 21.3 ) − 43.1 ( − 45.6 ) − 56.8
( − 70.2 ) − 60.9 ( − 77.6 ) − 61.5 ( − 78.7 ) − 62.8 ( − 81 ) − 63.4 ( − 82.1 ) − 63.2 ( − 81.8 ) − 61.7 ( − 79.1 ) − 54.3 ( − 65.7 ) − 40.1 ( − 40.2 ) − 29.1
( − 20.4 ) − 52.2 ( − 62 ) Record low ° C ( ° F ) − 41.1 ( − 42 ) − 58.
</item 8>

<item 9>
South Pole
Centrifugal force from the spin of the planet pulls the atmosphere toward the equator . The South Pole is colder than the North Pole because of the elevation
difference . The North Pole is a few feet from sea level . In midsummer , as the sun reaches its maximum elevation of about 23.5 degrees , high temperatures at
the South Pole in January average at − 25.9 ° C ( − 15 ° F ) . As the six - month `` day '' wears on and the sun gets lower , temperatures drop as well : they
reach − 45 ° C ( − 49 ° F ) around sunset ( late March ) and sunrise ( late September ) . In midwinter , the average temperature remains steady at around − 58 °
C ( − 72 ° F ) .
</item 9>

<item 10>
South Pole
The highest temperature ever recorded at the Amundsen -- Scott South Pole Station was − 12.3 ° C ( 9.9 ° F ) on Christmas Day , 2011 , and the lowest was − 82.8
° C ( − 117.0 ° F ) on June 23 , 1982 ( for comparison , the lowest temperature directly recorded anywhere on earth was − 89.2 ° C ( − 128.6 ° F ) at Vostok
Station on July 21 , 1983 , though − 93.2 ° C ( − 135.8 ° F ) was measured indirectly by satellite in East Antarctica between Dome A and Dome F in August 2010 )
. The South Pole has a desert climate , receiving very little precipitation . Air humidity is near zero . However , high winds can cause the blowing of snowfall
, and the accumulation of snow amounts to about 20 cm ( 8 in ) per year . The former dome seen in pictures of the Amundsen -- Scott station is partially buried
due to snow storms , and the entrance to the dome had to be regularly bulldozed to uncover it .
</item 10>
=== END ITEM id=ed8359315b630f2a ===

=== ITEM id=f8d35781fec5589f ===
Gold sentences and facts:
Sentence 0: The Sino - Indian War ( Hindi : भारत - चीन युद्ध Bhārat - Chīn Yuddh ) , also known as the Sino - Indian Border Conflict ( simplified Chinese : 中 印 边境 战争 ; traditional Chinese : 中 印 邊境 戰爭 ; pinyin : Zhōng - Yìn Biānjìng Zhànzhēng ) , was a war between China and India that occurred in 1962 . A disputed Himalayan border was the main pretext for war , but other issues played a role . There had been a series of violent border incidents after the 1959 Tibetan uprising , when India had granted asylum to the Dalai Lama . India initiated a Forward Policy in which it placed outposts along the border , including several north of the McMahon Line , the eastern portion of a Line of Actual Control proclaimed by Chinese Premier Zhou Enlai in 1959 .
  Fact 0.0: The Sino-Indian War is also known as the Sino-Indian Border Conflict.
  Fact 0.1: The Sino-Indian War's Hindi name is भारत - चीन युद्ध (Bhārat - Chīn Yuddh).
  Fact 0.2: The Sino-Indian War's simplified Chinese name is 中印边境战争.
  Fact 0.3: The Sino-Indian War's traditional Chinese name is 中印邊境戰爭.
  Fact 0.4: The Sino-Indian War's pinyin name is Zhōng-Yìn Biānjìng Zhànzhēng.
  Fact 0.5: The Sino-Indian War was a war between China and India.
  Fact 0.6: The Sino-Indian War occurred in 1962.
  Fact 0.7: A disputed Himalayan border was the main pretext for the Sino-Indian War.
  Fact 0.8: Other issues played a role in the Sino-Indian War.
  Fact 0.9: There had been a series of violent border incidents after the 1959 Tibetan uprising.
  Fact 0.10: India had granted asylum to the Dalai Lama at the time of the 1959 Tibetan uprising.
  Fact 0.11: India initiated a Forward Policy.
  Fact 0.12: In its Forward Policy, India placed outposts along the border.
  Fact 0.13: In its Forward Policy, India placed several outposts north of the McMahon Line.
  Fact 0.14: The McMahon Line is the eastern portion of a Line of Actual Control.
  Fact 0.15: The Line of Actual Control was proclaimed by Chinese Premier Zhou Enlai in 1959.

Retrieved items:
<item 1>
Sino-Indian War
According to Patterson , the Indian motives were threefold : Test Chinese resolve and intentions regarding India . Test whether India would enjoy Soviet backing
in the event of a Sino - Indian war . Create sympathy for India within the U.S. , with whom relations had deteriorated after the Indian annexation of Goa . On
10 July 1962 , 350 Chinese troops surrounded an Indian post in Chushul ( north of the McMahon Line ) but withdrew after a heated argument via loudspeaker . On
22 July , the Forward Policy was extended to allow Indian troops to push back Chinese troops already established in disputed territory . Whereas Indian troops
were previously ordered to fire only in self - defence , all post commanders were now given discretion to open fire upon Chinese forces if threatened . In
August , the Chinese military improved its combat readiness along the McMahon Line and began stockpiling ammunition , weapons and gasoline . Given his
foreknowledge of the coming Cuban Missile Crisis , Mao Zedong was able to persuade Nikita Khrushchev to reverse the Russian policy of backing India , at least
temporarily . In mid-October , the Communist organ Pravda encouraged peace between India and China .
</item 1>

<item 2>
Sino-Indian War
Retrieved 4 November 2010 . Bibliography ( edit ) Das Gupta , Amit R. ; Lüthi , Lorenz M. , eds. ( 2016 ) , The Sino - Indian War of 1962 : New perspectives ,
Taylor & Francis , ISBN 978 - 1 - 315 - 38892 - 2 Lüthi , Lorenz M. ( 2016 ) , `` India 's Relations with China , 1945 -- 1974 '' , Ibid , pp. 29 -- 47 Chaowu ,
Dai ( 2016 ) , `` From ' Hindi - Chini Bhai - Bhai ' to ' international class struggle ' against Nehru : China 's India policy and the frontier dispute , 1950
-- 62 '' , Ibid , pp. 68 -- 84 Fisher , Margaret W. ; Rose , Leo E. ; Huttenback , Robert A.
</item 2>

<item 3>
Sino-Indian War
On 16 October , this war plan was approved , and on the 18th , the final approval was given by the Politburo for a `` self - defensive counter-attack '' ,
scheduled for 20 October . Chinese offensive ( edit ) On 20 October 1962 , the Chinese People 's Liberation Army launched two attacks , 1000 kilometres apart .
In the western theatre , the PLA sought to expel Indian forces from the Chip Chap valley in Aksai Chin while in the eastern theatre , the PLA sought to capture
both banks of the Namka Chu river . Some skirmishes also took place at the Nathula Pass , which is in the Indian state of Sikkim ( an Indian protectorate at
that time ) . Gurkha rifles travelling north were targeted by Chinese artillery fire . After four days of fierce fighting , the three regiments of Chinese
troops succeeded in securing a substantial portion of the disputed territory . Eastern theatre ( edit ) Chinese troops launched an attack on the southern banks
of the Namka Chu River on 20 October .
</item 3>

<item 4>
Sino-Indian War
China 's first nuclear weapon test in October 1964 and its support of Pakistan in the 1965 India Pakistan War tended to confirm the American view of communist
world objectives , including Chinese influence over Pakistan . Lora Saalman opined in a study of Chinese military publications , that while the war led to much
blame , debates and ultimately acted as causation of military modernisation of India but the war is now treated as basic reportage of facts with relatively
diminished interest by Chinese analysts . India ( edit ) U.S. Ambassador to India John Kenneth Galbraith and Prime Minister Nehru conferring at the time of the
conflict . This photograph was taken by the United States Information Service ( USIS ) and sent to President John F. Kennedy with a letter from Galbraith dated
9 November 1962 . The aftermath of the war saw sweeping changes in the Indian military to prepare it for similar conflicts in the future , and placed pressure
on Indian prime minister Jawaharlal Nehru , who was seen as responsible for failing to anticipate the Chinese attack on India . Indians reacted with a surge in
patriotism and memorials were erected for many of the Indian troops who died in the war .
</item 4>

<item 5>
Sino-Indian War
( March 2017 ) ( Learn how and when to remove this template message ) Sino - Indian War ( 1962 ) Remembering a War : The 1962 India - China Conflict --
Rediff.com . Neville Maxwell : Henderson Brooks Report 1962 Sino - Indian War , Hindustan Times Why India lost the 1962 border war ? -- Tejas Patel War in the
Himalayas : 1962 Indo - Sino Conflict ( includes official war history ) from History Division , Ministry of Defence , Government of India Critical Asian Studies
Article : Sino Indian War 1962 India , China to speed up border dispute talks : 2005 Xinhuanet The Rediff Special / Claude Arpi 1962 War and Its Implications fr
Sino - India Relations Historical maps of the Sino - Indian border ( in Chinese ) Conflict in Kashmir : Selected Internet Resources by the Library , University
of California , Berkeley , USA ; ( ( University of California , Berkeley Library Bibliographies and Web - Bibliographies list ) Frontier India India - China
Section China , India , and the fruits of Nehru 's folly by Venkatesan Vembu , Daily News & Analysis , 6 June
</item 5>

<item 6>
Graph query row:
war: Sino-Indian War
war_date: 20 October -- 21 November 1962
war_score: None
relationship: RELATED_TO
connected_entity: China
outcome: None
result: None
</item 6>

<item 7>
Sino-Indian War
India 's stance that China withdraw from Aksai Chin caused continual deterioration of the diplomatic situation to the point that internal forces were pressuring
Nehru to take a military stance against China . 1960 meetings to resolve the boundary question ( edit ) In 1960 , based on an agreement between Nehru and Zhou
Enlai , officials from India and China held discussions in order to settle the boundary dispute . China and India disagreed on the major watershed that defined
the boundary in the western sector . The Chinese statements with respect to their border claims often misrepresented the cited sources . The Forward policy (
edit ) At the beginning of 1961 , Nehru appointed General B.M. Kaul as army Chief of General Staff , but he refused to increase military spending and prepare
for a possible war . According to James Barnard Calvin of the U.S. Navy , in 1959 , India started sending Indian troops and border patrols into disputed areas .
This program created both skirmishes and deteriorating relations between India and China . The aim of this policy was to create outposts behind advancing
Chinese troops to interdict their supplies , forcing them north of the disputed line .
</item 7>

<item 8>
Sino-Indian War
Sino - Indian war - Wikipedia Sino - Indian war Jump to : navigation , search The examples and perspective in this article may not include all significant
viewpoints . Please improve the article or discuss the issue . ( September 2017 ) ( Learn how and when to remove this template message ) Sino - Indian War The
Sino - Indian War was fought between India and China Date 20 October -- 21 November 1962 ( 1 month and 1 day ) Location Aksai Chin and North - East Frontier
Agency Result Chinese victory Belligerents India China Commanders and leaders Brij Mohan Kaul ( Chief of General Staff of the Indian Army ) Sarvepalli
Radhakrishnan ( President of India ) Jawaharlal Nehru ( Prime Minister of India ) V.K.
</item 8>

<item 9>
Sino-Indian War
Unable to reach political accommodation on disputed territory along the 3,225 - kilometre - long Himalayan border , the Chinese launched simultaneous offensives
in Ladakh and across the McMahon Line on 20 October 1962 , coinciding with the Cuban Missile Crisis . Chinese troops advanced over Indian forces in both
theatres , capturing Rezang la in Chushul in the western theatre , as well as Tawang in the eastern theatre . The war ended when China declared a ceasefire on
20 November 1962 , and simultaneously announced its withdrawal to its claimed ' line of actual control ' . The Sino - Indian War is notable for the harsh
mountain conditions under which much of the battle took place , entailing large - scale combat at altitudes of over 4,000 metres ( 14,000 feet ) . The Sino -
Indian War was also noted for the non-deployment of the navy or air force by either the Chinese or Indian side .
</item 9>

<item 10>
Sino-Indian War
In mid-October , the Communist organ Pravda encouraged peace between India and China . When the Cuban Missile Crisis ended and Mao 's rhetoric changed , however
, Russia reversed course . Confrontation at Thag La ( edit ) In June 1962 , Indian forces established an outpost at Dhola , on the southern slopes of the Thag
La Ridge . Dhola lay north of the McMahon Line but south of the ridges along which India interpreted the McMahon Line to run . In August , China issued
diplomatic protests and began occupying positions at the top of Thag La . On 8 September , a 60 - strong PLA unit descended to the south side of the ridge and
occupied positions that dominated one of the Indian posts at Dhola . Fire was not exchanged , but Nehru said to the media that the Indian Army had instructions
to `` free our territory '' and the troops had been given discretion to use force . On 11 September , it was decided that `` all forward posts and patrols were
given permission to fire on any armed Chinese who entered Indian territory '' .
</item 10>

<item 11>
Sino-Indian War
^ Jump up to : Sukumaran , R. ( July 2003 ) , `` 1962 India - China War and Kargil 1999 : Restrictions on Air Power '' , Strategic analysis , 27 ( 3 ) ,
archived from the original on 19 November 2016 ^ Jump up to : Malhotra , Inder ( 5 December 2008 ) . `` Ghosts of black November '' . Indian Express . Archived
from the original on 29 March 2013 . Retrieved 9 January 2013 . Jump up ^ Manoj Joshi , `` Line of Defence '' , Times of India , 21 October 2000 ^ Jump up to :
Battle of Namka Chu , 10 Oct -- 16 Nov 1962 , Bharat Rakshak , archived from the original on 10 August 2002 Jump up ^ People 's Daily , 22 September 1962 issue
, pp.
</item 11>

<item 12>
Sino-Indian War
The Sino - Indian War ( Hindi : भारत - चीन युद्ध Bhārat - Chīn Yuddh ) , also known as the Sino - Indian Border Conflict ( simplified Chinese : 中 印 边境 战争 ;
traditional Chinese : 中 印 邊境 戰爭 ; pinyin : Zhōng - Yìn Biānjìng Zhànzhēng ) , was a war between China and India that occurred in 1962 . A disputed Himalayan
border was the main pretext for war , but other issues played a role . There had been a series of violent border incidents after the 1959 Tibetan uprising ,
when India had granted asylum to the Dalai Lama . India initiated a Forward Policy in which it placed outposts along the border , including several north of the
McMahon Line , the eastern portion of a Line of Actual Control proclaimed by Chinese Premier Zhou Enlai in 1959 .
</item 12>

<item 13>
Sino-Indian War
1 ^ Jump up to : The Sino - Indian Border Dispute , Section 3 : 1961 -- 62 ( PDF ) , Central Intelligence Agency , 5 May 1964 , archived from the original ( PDF
) on 1 July 2007 ^ Jump up to : Swaminathan , R. , Lessons of 1962 : A stock taking after 40 years , South Asia Analysis Group , archived from the original on
25 June 2003 ^ Jump up to : China feared military coup in India during 60s Archived 30 September 2007 at the Wayback Machine . DNA India Jump up ^ Mark Ames and
Alexander Zaitchik ( 2 December 2012 ) . `` James Bond and the killer bag lady '' . Salon.com . Archived from the original on 5 February 2017 . Retrieved 10
March 2017 . ^ Jump up to : Battle of Walong , 18 Oct - 16 Nov 1962 , Bharat Rakshak , archived from the original on 15 June 2002 Jump up ^ e.g.
</item 13>

<item 14>
Sino-Indian War
India 's Home Minister declared , `` If the Chinese will not vacate the areas occupied by it , India will have to repeat what it did in Goa . India will
certainly drive out the Chinese forces '' , while another member of the Indian Congress Party pronounced , `` India will take steps to end ( Chinese )
aggression on Indian soil just as it ended Portuguese aggression in Goa '' . By mid-1962 , it was apparent to the Chinese leadership that negotiations had
failed to make any progress , and the Forward Policy was increasingly perceived as a grave threat as Delhi increasingly sent probes deeper into border areas and
cut off Chinese supply lines . Foreign Minister Marshal Chen Yi commented at one high - level meeting , `` Nehru 's forward policy is a knife . He wants to put
it in our heart . We can not close our eyes and await death . '' The Chinese leadership believed that their restraint on the issue was being perceived by India
as weakness , leading to continued provocations , and that a major counterblow was needed to stop perceived Indian aggression .
</item 14>

<item 15>
Sino-Indian War
It is noteworthy that the buildup and offensive from China occurred concurrently with the 13 - day Cuban Missile Crisis ( 16 -- 28 October 1962 ) that saw both
the United States and the Soviet Union confronting each other , and India did not receive assistance from either of these world powers until the Cuban Missile
Crisis was resolved . Contents ( hide ) 1 Location 2 Background 2.1 Aksai Chin 2.2 The McMahon Line 3 Events leading up to war 3.1 Tibet and the border dispute
3.2 1960 meetings to resolve the boundary question 3.3 The Forward Policy 3.4 Early incidents 4 Confrontation at Thag La 5 Chinese and Indian preparations 5.1
Motives 5.2 Military planning 6 Chinese offensive 6.1 Eastern theatre 6.2 Western theatre 7 Lull in the fighting 8 Continuation of war 8.1 Eastern theatre 8.2
Western theatre 9 Ceasefire 10 World opinion 11 Involvement of other nations 12 Aftermath 12.1 China 12.2 India 12.2.
</item 15>

<item 16>
Sino-Indian War
However , Indian patrols south of the McMahon line were expelled and suffered casualties in the Chinese attack . Zhou also told Nixon that Chairman Mao ordered
the troops to return to show good faith . The Indian government maintains that the Chinese military could not advance further south due to logistical problems
and the cut - off of resource supplies . While Western nations did not view Chinese actions favourably because of fear of the Chinese and competitiveness ,
Pakistan , which had had a turbulent relationship with India ever since the Indian partition , improved its relations with China after the war . Prior to the
war , Pakistan also shared a disputed boundary with China , and had proposed to India that the two countries adopt a common defence against `` northern ''
enemies ( i.e. China ) , which was rejected by India . However , China and Pakistan took steps to peacefully negotiate their shared boundaries , beginning on 13
October 1962 , and concluding in December of that year . Pakistan also expressed fear that the huge amounts of western military aid directed to India would
allow it to threaten Pakistan 's security in future conflicts .
</item 16>

<item 17>
Sino-Indian War
China 's heavy artillery facing Taiwan could then be moved to Tibet . It took China six to eight months to gather the resources needed for the war , according
to Anil Athale , author of the official Indian history . The Chinese sent a large quantity of non-military supplies to Tibet through the Indian port of Calcutta
. Early incidents ( edit ) Various border conflicts and `` military incidents '' between India and China flared up throughout the summer and autumn of 1962 . In
May , the Indian Air Force was told not to plan for close air support , although it was assessed as being a feasible way to counter the unfavourable ratio of
Chinese to Indian troops . In June , a skirmish caused the deaths of dozens of Chinese troops . The Indian Intelligence Bureau received information about a
Chinese buildup along the border which could be a precursor to war . During June -- July 1962 , Indian military planners began advocating `` probing actions ''
against the Chinese , and accordingly , moved mountain troops forward to cut off Chinese supply lines . According to Patterson , the Indian motives were
threefold : Test Chinese resolve and intentions regarding India .
</item 17>

<item 18>
Graph query row:
war: Sino-Indian War
war_date: 20 October -- 21 November 1962
war_score: None
relationship: LOCATED_IN
connected_entity: Himalayan border
outcome: None
result: None
</item 18>

<item 19>
Sino-Indian War
The CIA later revealed that at that time the Chinese had neither the fuel nor runways long enough for using their air force effectively in Tibet . Indians in
general became highly sceptical of China and its military . Many Indians view the war as a betrayal of India 's attempts at establishing a long - standing peace
with China and started to question the once popular `` Hindi - Chini bhai - bhai '' ( meaning `` Indians and Chinese are brothers '' ) . The war also put an end
to Nehru 's earlier hopes that India and China would form a strong Asian Axis to counteract the increasing influence of the Cold War bloc superpowers . The
unpreparedness of the army was blamed on Defence Minister Menon , who resigned his government post to allow for someone who might modernise India 's military
further . India 's policy of weaponisation via indigenous sources and self - sufficiency was thus cemented . Sensing a weakened army , Pakistan , a close ally
of China , began a policy of provocation against India by infiltrating Jammu and Kashmir and ultimately triggering the Second Kashmir War with India in 1965 and
Indo - Pakistani war of 1971 .
</item 19>

<item 20>
Sino-Indian War
Xu Yan , prominent Chinese military historian and professor at the PLA 's National Defense University , gives an account of the Chinese leadership 's decision
to go to war . By late September 1962 , the Chinese leadership had begun to reconsider their policy of `` armed coexistence '' , which had failed to address
their concerns with the forward policy and Tibet , and consider a large , decisive strike . On 22 September 1962 , the People 's Daily published an article
which claimed that `` the Chinese people were burning with ' great indignation ' over the Indian actions on the border and that New Delhi could not ' now say
that warning was not served in advance ' . '' Military planning ( edit ) The Indian side was confident war would not be triggered and made little preparations .
India had only two divisions of troops in the region of the conflict . In August 1962 , Brigadier D.K. Palit claimed that a war with China in the near future
could be ruled out . Even in September 1962 , when Indian troops were ordered to `` expel the Chinese '' from Thag La , Maj . General J.S.
</item 20>
=== END ITEM id=f8d35781fec5589f ===
