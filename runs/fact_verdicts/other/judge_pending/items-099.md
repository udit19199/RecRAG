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

This file has 3 items.

=== ITEM id=904983a35a8e190d ===
Gold sentences and facts:
Sentence 0: The Rhine -- Herne Canal ( German : Rhein - Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks . The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′ 1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿ 51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) .
  Fact 0.0: The Rhine-Herne Canal (German: Rhein-Herne-Kanal) is a transportation canal.
  Fact 0.1: The Rhine-Herne Canal is 45.6 kilometres long (28.3 miles).
  Fact 0.2: The Rhine-Herne Canal is in the Ruhr area of North Rhine-Westphalia, Germany.
  Fact 0.3: The Rhine-Herne Canal has five canal locks.
  Fact 0.4: The canal was built over a period of eight years, from 5 April 1906 to 14 July 1914.
  Fact 0.5: The canal connects the harbour in Duisburg on the Rhine with the Dortmund-Ems Canal near Henrichenburg.
  Fact 0.6: The Duisburg harbour is at coordinates 51°26′59″N 6°46′1″E.
  Fact 0.7: The Henrichenburg end is at coordinates 51°37′1″N 7°19′19″E.
  Fact 0.8: The canal follows the valley of the Emscher.
  Fact 0.9: The canal was widened in the 1980s.
  Fact 0.10: The Rhein-Herne canal ship was designed specifically for this canal.
  Fact 0.11: The Rhein-Herne canal ship normally has a capacity of about 1300 to 1350 tons.
  Fact 0.12: The Rhein-Herne canal ship has a maximum draft of 2.50 metres (8.2 ft).
  Fact 0.13: The Rhein-Herne canal ship has a length of approximately 80 metres (260 ft).
  Fact 0.14: The Rhein-Herne canal ship has a maximum beam of 9.50 metres (31.2 ft).

Retrieved items:
<item 1>
Rhine–Herne Canal
The terminal is used as a mooring for pleasure craft . It forms part of the Waltrop lock park . Ecosystem ( edit ) Fish that inhabit the canal include European
eel , European carp , zander , carp bream , common roach and common rudd , as well as the less common pike and rainbow trout . Cities ( edit ) Duisburg
Oberhausen Essen Bottrop Gelsenkirchen Herne Recklinghausen Castrop - Rauxel Waltrop Datteln Wikimedia Commons has media related to Rhein - Herne - Kanal .
References and notes ( edit ) Jump up ^ Route A42 of the Federal Motorways now partly follows the route of the disused canal , ie . the section from the port at
the Friedrich der Große coal mine to Bahnhofstraße in Herne .
</item 1>

<item 2>
Rhine–Herne Canal
The former mine railway , which starts at the harbour is now a walking and biking trail . Port Victor ( edit ) Looking east - northeast towards Port Victor on
the Rhine - Herne Canal The Victor Harbor ( Hafen Victor ) was created to serve the former colliery ' Victor ' which finished all operations in 1973 . The port
is in the city of Castrop - Rauxel in the vicinity of Schloss Bladenhorst ( Castle ' Blade Horst ' ) , about 2 kilometres ( 1.2 mi ) upstream from the Hafen der
Zeche Friedrich der Große also on the south bank . Today the port still handles coal with the help of two gantry cranes . Port Rütgers ( edit ) Looking east
towards Port Rütgers Port Rütgers ( Hafen Rütgers ) is the port of Rütgers Chemicals ( founded by Julius Rütgers ) and is about 500 metres ( 1,600 ft ) upstream
of the Port Victor on the east side of the canal after the canal makes a slight bend to the north . The main product dealt with here is pitch obtained from coal
tar from the refining of coal .
</item 2>

<item 3>
Rhine–Herne Canal
The port consists of a doubled sided canal side quay together with a harbour port at right angles onto the canal , which together form a water area of 63,000
square metres ( 680,000 sq ft ) with associated dock - land of 300,000 square metres ( 3,200,000 sq ft ) The dock handles bulk goods such as solid mineral fuels
, petroleum and chemical products , stone , earth and iron and steel as well as recyclable materials , and is an important transhipment point . City port of
Gelsenkirchen ( edit ) The port of Gelsenkirchen The port of the city of Gelsenkirchen ( Stadthafen Gelsenkirchen ) was opened in July 1914 and is the oldest
port on the Rhine -- Herne Canal . The port has two docks branched from the canal situated just east of the lock at Gelsenkirchen and has a water surface of
117,800 square metres ( 1,268,000 sq ft ) .
</item 3>

<item 4>
Rhine–Herne Canal
The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′
1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿
51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s .
</item 4>

<item 5>
Rhine–Herne Canal
It was named after the nearby Castle Grimberg , of which today only the foundations remain . Built in 1914 by the Gelsenkirchener Bergwerks AG ( GBAG ) to
provide a link to the GBAG mines of Rheinelbe , Alma and Pluto as well as supplying the ironworks of ' Schalker group ' with imported ore . Around the same time
, and up to 1929 the industrial railway of Erzbahn was built , serving the Schalker and Bochum group iron and steelworks . Between 1937 and 1968 Grimberg
harbour was one of the major ports on the canal . In 1968 steel production at the southern end of the Erzbahn at Bochum ended , in 1982 the Schalker works
closed - with this the use of the port for transport of iron ore ended . Such was the emphasis on iron ore that much of the port now stands empty , part of it
nowadays is used for the processing of recycled materials for the building industry , as well as a storage facility .
</item 5>

<item 6>
Rhine–Herne Canal
Jump up ^ Stadthafen Essen route-industriekultur.de Jump up ^ Hafen Gelsenkirchen hafen-ge.de Jump up ^ Stadthafen Gelsenkirchen route-industriekultur.de Jump
up ^ Hafen Grimberg und Erzbahn route-industrielkultur.de ^ Jump up to : Westhafen Wanne is more clearly on the north bank of the canal , with Osthafen Wanne
almost directly opposite on the south bank . Both are just east of the Schleuse Wanne - Eickel ( Wanne - Eickel lock ) Jump up ^ In German the port is named
Stadthafen Recklinghausen ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost
multimap.com ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost maps.google.co.uk Jump
up ^ Hafen Victor route-industriekultur.
</item 6>

<item 7>
Rhine–Herne Canal
From here maintenance and repair work are organised and performed . Oberhausen marina ( edit ) The Oberhausen marina is a yacht port opened in 2004 in close
proximity to the CentrO shopping centre . The port has a water depth of 2.5 metres ( 8.2 ft ) and over 13 bridges . Also at the Oberhausen marina are the
attractions Sealife Oberhausen and Oberhausen Modellbahn World . City port of Essen ( edit ) The Stadthafen Essen ( City port of Essen ) is the youngest port on
the Rhine -- Herne Canal opened in 1934 by the city of Essen , and operated since 1987 by Stadtwerke Essen .
</item 7>

<item 8>
Rhine–Herne Canal
The 6,900 - square - metre ( 1.7 - acre ) harbor basin was built from 1897 to 1898 when the section of the canal ( the then branch channel of the Dortmund - Ems
Canal ) , was already flooded . In 1912 , at the colliery port handled 360,096 tonnes of goods . In 1913 the docks expanded . Because of mining subsidence by
1954 the quaywall had to be increased by 2.50 metres ( 8.2 ft ) . In the 1980s , it was leased to Automobil - und Motorbootsport - Club Castrop - Rauxel e . V (
The car and motorboat club of Castrop - Rauxel ) and is used from recreational boating , being no longer used by Ruhrkohle AG , and contains many small boats .
The former mine railway , which starts at the harbour is now a walking and biking trail .
</item 8>

<item 9>
Rhine–Herne Canal
Rhine -- Herne canal - wikipedia Rhine -- Herne canal Jump to : navigation , search View from the Gasometer Oberhausen The Rhine -- Herne Canal ( German : Rhein
- Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks .
</item 9>

<item 10>
Autobahn
Parts of the HaFraBa were completed in the late 1930s and early 1940s , but construction eventually was halted by World War II . The first public road of this
kind was completed in 1932 between Cologne and Bonn and opened by Konrad Adenauer ( Lord Mayor of Cologne and future Chancellor of West Germany ) on 6 August
1932 . Today , that road is the Bundesautobahn 555 . This road was not yet called Autobahn and lacked a center median like modern motorways , but instead was
termed a Kraftfahrstraße ( `` motor vehicle road '' ) with two lanes each direction without intersections , pedestrians , bicycles , or animal - powered
transportation . One of the center pier - free bridges over the former Dessauer Rennstrecke on Autobahn A9 Just days after the 1933 Nazi takeover , Adolf Hitler
enthusiastically embraced an ambitious autobahn construction project , appointing Fritz Todt , the Inspector General of German Road Construction , to lead it .
</item 10>

<item 11>
Rhine–Herne Canal
google.co.uk Jump up ^ Hafen Victor route-industriekultur.de Jump up ^ Hafen Marmorit is about 1km upstream from Hafen Luck Jump up ^ Schleusenpark Waltrop
Waltrop lock park route-industriekultur.de Coordinates : 51 ° 31 ′ 52 '' N 7 ° 3 ′ 25 '' E ﻿ / ﻿ 51.53111 ° N 7.05694 ° E ﻿ / 51.53111 ; 7.05694 Retrieved from
`` https://en.wikipedia.org/w/index.php?title=Rhine -- Herne_Canal&oldid = 778835668 '' Categories : Canals in Germany Federal waterways in Germany Canals
opened in 1914 Ruhr basin Hidden categories : Articles containing German - language text Articles to be expanded from December 2009 All articles to be expanded
Articles using small message boxes Coordinates on Wikidata Use dmy dates from January 2011 Talk Contents About Wikipedia Deutsch Esperanto Français Nederlands
Polski Русский Edit links This page was last edited on 5 May 2017 ,
</item 11>

<item 12>
Rhine–Herne Canal
A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening . Instead of the old sluice of 165 metres ( 541 ft ) in length and
10 metres ( 33 ft ) in breadth a new sluice chamber with a usable length of 190 metres ( 620 ft ) and a breadth of 12 metres ( 39 ft ) were commissioned , so
that bigger ships with lighters ( barges ) as specified in Euro class II can pass through the sluice gates . Ports ( edit ) Duisburg ( edit ) Main article :
Duisburg § Duisburg Port The canal begins in Duisburg along with the Schifffahrtskanal ; connected to land by three bays of the Kanalhafen , and to the rest of
the world via the Rhine . The Rhine - Herne Canal headquarters is in the Meiderich district of Duisburg , it serves as the water and shipping management canal
and its locks from Essen to Herne . From here maintenance and repair work are organised and performed .
</item 12>

<item 13>
Rhine–Herne Canal
The main product dealt with here is pitch obtained from coal tar from the refining of coal . The port has a Pneumatic barrier . Port Luck ( edit ) Port Luck
Port Luck ( Hafen Luck ) belongs to the construction and building materials company Luck located on the east bank , a little more than 2 kilometres upstream of
Rütgers Chemicals . Port Marmorit ( edit ) Port marmorit with its single fixed crane Port Marmorit ( Hafen Marmorit ) is the port of cement and lime mortar
manufacturer and distributor Marmorit Knauf GmbH located north of a disused canal side channel and just north of the bridge carrying Wartburgstraße (
Wartburgstreet ) . The actual facility consists of little more than a pier . Waltrop lock park ( edit ) Here after 45.6 kilometres ( 28.3 mi ) ends ( or begins
) the Rhine -- Herne Canal , which meets the Dortmund - Ems canal ( at the 14.7 - kilometre mark ) near the old Henrichenburg boat lift ( replaced in 1962 by a
newer lock , and in 1989 by a new larger lock ) .
</item 13>

<item 14>
Rhine–Herne Canal
The industrial port is ~ 900 by 60 metres ( 2,950 by 200 ft ) and the trading port ~ 500 by 75 metres ( 1,640 by 246 ft ) . A private railway of length 18.4
kilometres ( 11.4 mi ) is operated which is linked to the tracks of the Deutsche Bahn Formerly the port dealt mainly with coal and mining products , now the
port is a major hub for petroleum products and second - largest inland port for cereals in North Rhine - Westphalia . It is operated by the Gelsenkirchener
Logistik - , Hafen - und Servicegesellschaft ( Gelsenkirchener logistics , harbour and service company . ) a subsidiary of Stadtwerke Gelsenkirchen . Port
Grimberg ( edit ) The port at Grimberg Hafen Grimberg ( Port Grimberg ) is on the south canal bank in Gelsenkirchen , near the city boundary to Herne . It was
named after the nearby Castle Grimberg , of which today only the foundations remain .
</item 14>

<item 15>
Rhine–Herne Canal
In recent decades , the port was abandoned . However through the actions of the company ' United Mills ' grain shipments were made using a mobile crane . Since
late 2007 , the port has expanded and a grain loading plant installed : new mills and silos have been installed . Port of the Frederick the Great mine ( edit )
The Hafen der Zeche Friedrich der Große ( Frederick the Great mine port ) is directly south of the Port of the King Ludwig mine , as of 2009 the port is the
site of an industrial estate named the Industriegebeit Friedrich der Große . The harbour which is cut parallel to the canal is still extant , but without fixed
infrastructure , cranes etc . Port of the King Ludwig mine ( edit ) The Hafen der Zeche König Ludwig served the coal transported from , and deliveries to the
former King Ludwig mine . It is located at kilometer 38 of the canal , just upstream of the Herne Ost lock , on the north bank opposite the Hafen der Zeche
Friedrich der Große ( Frederick the Great mine port ) .
</item 15>

<item 16>
Rhine–Herne Canal
Ports Wanne west and Wanne east ( edit ) See also : Wanne - Herner Eisenbahn und Hafen Like many other the port of Westhafen Wanne ( Wanne west harbour ) was
originally built for the mutual benefit of the mines and canal , with a railway connecting the two . Today the quayside still has coal traffic and associated
industries . The docks of the port at Wanner West were filled in to make room for the Güterverkehrszentrum Emscher - a logistics ( road , rail and river )
centre working in association with other companies . The Wanne - Herner Eisenbahn und Hafen GmbH ( WHE ) operates both the remaining canal side docks and the
associated railway . The Osthafen Wanne ( Port Wanne east ) are also operated by the WHE ; the ports and rail link serves a major scrap metal works . City port
of Recklinghausen ( edit ) Recklinghausen port ( 2008 ) grain terminal Originally the city of Recklinghausen had no access to the canal ; through an exchange of
land with the city of Herne the city gained access to the canal .
</item 16>

<item 17>
Rhine–Herne Canal
at 13 : 49 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 17>

<item 18>
Rhine–Herne Canal
It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a
maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) . Originally the Rhine -
Herne canal ended in Herne , where it met a branch of the Dortmund - Ems - Kanal running from Henrichenburg to Herne , the intersection situated just above the
East Herne lock . After the closure of the last part of the Henrichenburg to Herne canal , the Henrichenburg - Herne section of the Dortmund - Ems was added to
the Rhein - Herne Canal .
</item 18>

<item 19>
Rhine–Herne Canal
As well as this , water from the Lippe river to the east is brought in through the Datteln - Hamm Canal . Locks ( edit ) This section needs expansion . You can
help by adding to it . ( December 2009 ) Duisburg - Meiderich sluicegate ( edit ) In 1980 the current sluicegate was completed , including a 24 - metre - high (
79 ft ) under-gate and control platform , which has now become a visible yellow landmark in the Ruhr landscape . The intended harbour of the old lock is today
underwater and part of the foundations of the canal walls . This harbour was meant to be a possible spot for the eventual significant reconstruction of the lock
, but it was never used for this purpose . A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening .
</item 19>

<item 20>
Rhine–Herne Canal
Contents ( hide ) 1 Water system 2 Locks 2.1 Duisburg - Meiderich sluicegate 3 Ports 3.1 Duisburg 3.2 Oberhausen marina 3.3 City port of Essen 3.4 City port of
Gelsenkirchen 3.5 Port Grimberg 3.6 Ports Wanne west and Wanne east 3.7 City port of Recklinghausen 3.8 Port of the Frederick the Great mine 3.9 Port of the
King Ludwig mine 3.10 Port Victor 3.11 Port Rütgers 3.12 Port Luck 3.13 Port Marmorit 3.14 Waltrop lock park 4 Ecosystem 5 Cities 6 References and notes Water
system ( edit ) The distribution of water in the canal is realised through five pump stations . Located at Duisburg - Meiderich , Oberhausen , Gelsenkirchen ,
Wanne - Eickel and East Herne , they pump water from the Rhine into the canal at each stage .
</item 20>
=== END ITEM id=904983a35a8e190d ===

=== ITEM id=940b896a6a56e1d0 ===
Gold sentences and facts:
Sentence 0: 2017 World Series Team ( Wins ) Manager ( s ) Season Houston Astros ( 4 ) A.J. Hinch 101 -- 61 (. 623 ) Los Angeles Dodgers ( 3 ) Dave Roberts 104 -- 58 (. 642 ) Dates October 24 -- November 1 MVP George Springer ( Houston ) Umpires Phil Cuzzi ( Games 1 -- 2 ) , Gerry Davis ( crew chief ) , Laz Díaz , Dan Iassogna , Bill Miller , Paul Nauert , Mark Wegner ( Games 3 -- 7 ) ALCS Houston Astros defeated New York Yankees , 4 -- 3 NLCS Los Angeles Dodgers defeated Chicago Cubs , 4 -- 1 Broadcast Television Fox Fox Deportes MLB International TV announcers Joe Buck , John Smoltz , Ken Rosenthal , and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez , and Jaime Motta ( Fox Deportes ) Matt Vasgersian and Buck Martinez ( MLB International ) Radio ESPN Radio ESPN Deportes Radio Sportstalk 790 ( HOU -- English ) FM 94.1 HD3 ( HOU -- Spanish ) AM 570 LA Sports ( LAD -- English ) Univision America 1020 ( LAD -- Spanish ) Radio Korea 1540 ( LAD -- Korean ) Radio announcers Dan Shulman and Aaron Boone ( ESPN ) Eduardo Ortega , Renato Bermúdez , José Francisco Rivera , and Orlando Hernández ( ESPN Deportes ) Robert Ford and Steve Sparks ( HOU -- English ) Alex Treviño and Francisco Romero ( HOU -- Spanish ) Charley Steiner and Rick Monday ( LAD -- English ) Jaime Jarrín and Jorge Jarrín ( LAD -- Spanish ) Richard Choi and Chong Ho Yim ( LAD -- Korean ) World Series Program ← 2016 World Series
  Fact 0.0: The 2017 World Series table lists the Houston Astros as the team with 4 wins.
  Fact 0.1: The 2017 World Series table lists the Los Angeles Dodgers as the team with 3 wins.
  Fact 0.2: A.J. Hinch managed the Houston Astros in the 2017 season, with a record of 101 wins and 61 losses (.623).
  Fact 0.3: Dave Roberts managed the Los Angeles Dodgers in the 2017 season, with a record of 104 wins and 58 losses (.642).
  Fact 0.4: The 2017 World Series was played from October 24 to November 1.
  Fact 0.5: George Springer of the Houston Astros was the MVP of the 2017 World Series.
  Fact 0.6: Phil Cuzzi was an umpire for Games 1 and 2 of the 2017 World Series.
  Fact 0.7: Gerry Davis was the crew chief umpire of the 2017 World Series.
  Fact 0.8: Laz Diaz was an umpire of the 2017 World Series.
  Fact 0.9: Dan Iassogna was an umpire of the 2017 World Series.
  Fact 0.10: Bill Miller was an umpire of the 2017 World Series.
  Fact 0.11: Paul Nauert was an umpire of the 2017 World Series.
  Fact 0.12: Mark Wegner was an umpire for Games 3 to 7 of the 2017 World Series.
  Fact 0.13: The Houston Astros defeated the New York Yankees 4 to 3 in the 2017 ALCS.
  Fact 0.14: The Los Angeles Dodgers defeated the Chicago Cubs 4 to 1 in the 2017 NLCS.
  Fact 0.15: The 2017 World Series was broadcast on Fox television.
  Fact 0.16: The 2017 World Series was broadcast on Fox Deportes.
  Fact 0.17: The 2017 World Series was broadcast on MLB International TV.
  Fact 0.18: Joe Buck, John Smoltz, Ken Rosenthal and Tom Verducci were TV announcers on Fox.
  Fact 0.19: Rolando Nichols, Carlos Alvarez, Edgar Gonzalez and Jaime Motta were TV announcers on Fox Deportes.
  Fact 0.20: Matt Vasgersian and Buck Martinez were TV announcers on MLB International.
  Fact 0.21: The 2017 World Series was broadcast on ESPN Radio.
  Fact 0.22: The 2017 World Series was broadcast on ESPN Deportes Radio.
  Fact 0.23: Sportstalk 790 carried the Houston Astros English radio broadcast.
  Fact 0.24: FM 94.1 HD3 carried the Houston Astros Spanish radio broadcast.
  Fact 0.25: AM 570 LA Sports carried the Los Angeles Dodgers English radio broadcast.
  Fact 0.26: Univision America 1020 carried the Los Angeles Dodgers Spanish radio broadcast.
  Fact 0.27: Radio Korea 1540 carried the Los Angeles Dodgers Korean radio broadcast.
  Fact 0.28: Dan Shulman and Aaron Boone were radio announcers on ESPN.
  Fact 0.29: Eduardo Ortega, Renato Bermudez, Jose Francisco Rivera and Orlando Hernandez were radio announcers on ESPN Deportes.
  Fact 0.30: Robert Ford and Steve Sparks were English radio announcers for the Houston Astros.
  Fact 0.31: Alex Trevino and Francisco Romero were Spanish radio announcers for the Houston Astros.
  Fact 0.32: Charley Steiner and Rick Monday were English radio announcers for the Los Angeles Dodgers.
  Fact 0.33: Jaime Jarrin and Jorge Jarrin were Spanish radio announcers for the Los Angeles Dodgers.
  Fact 0.34: Richard Choi and Chong Ho Yim were Korean radio announcers for the Los Angeles Dodgers.
  Fact 0.35: The 2017 World Series followed the 2016 World Series.
Sentence 1: The 2017 World Series was the championship series of Major League Baseball 's ( MLB ) 2017 season . The 113th edition of the World Series , it was played between October 24 and November 1 . The series was a best - of - seven playoff between the National League ( NL ) champion Los Angeles Dodgers and the American League ( AL ) champion Houston Astros . It was sponsored by the internet television service YouTube TV and officially known as the World Series presented by YouTube TV .
  Fact 1.0: The 2017 World Series was the championship series of Major League Baseball's 2017 season.
  Fact 1.1: The 2017 World Series was the 113th edition of the World Series.
  Fact 1.2: The 2017 World Series was played between October 24 and November 1.
  Fact 1.3: The 2017 World Series was a best-of-seven playoff.
  Fact 1.4: The 2017 World Series was played between the National League champion Los Angeles Dodgers.
  Fact 1.5: The 2017 World Series was played between the American League champion Houston Astros.
  Fact 1.6: The 2017 World Series was sponsored by the internet television service YouTube TV.
  Fact 1.7: The 2017 World Series was officially known as the World Series presented by YouTube TV.

Retrieved items:
<item 1>
2017 World Series
`` Overview of World Series home - field advantage '' . Major League Baseball . Retrieved November 2 , 2017 . We are just a week away from the World Series
presented by YouTube TV Jump up ^ `` Astros , Dodgers complete record - setting World Series '' . ESPN . November 2 , 2017 . Retrieved November 2 , 2017 . ^
Jump up to : Castrovince , Anthony ( November 1 , 2017 ) . `` Springer swats his way to MVP honors '' . Major League Baseball . Retrieved November 2 , 2017 .
Jump up ^ Schoenfield , David ( November 2 , 2017 ) . `` George Springer wins World Series MVP , ties record with five homers '' . ESPN . Retrieved November 2 ,
2017 . Jump up ^ Whicker , Mark ( October 22 , 2017 ) . `` Whicker : Dodgers , Houston Astros try to rekindle their 80s rivalry '' . Orange County Register .
Retrieved October 25 , 2017 .
</item 1>

<item 2>
2017 World Series
and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez , and Jaime Motta ( Fox Deportes ) Matt Vasgersian and Buck Martinez ( MLB
International ) Radio ESPN Radio ESPN Deportes Radio Sportstalk 790 ( HOU -- English ) FM 94.1 HD3 ( HOU -- Spanish ) AM 570 LA Sports ( LAD -- English )
Univision America 1020 ( LAD -- Spanish ) Radio Korea 1540 ( LAD -- Korean ) Radio announcers Dan Shulman and Aaron Boone ( ESPN ) Eduardo Ortega , Renato
Bermúdez , José Francisco Rivera , and Orlando Hernández ( ESPN Deportes ) Robert Ford and Steve Sparks ( HOU -- English ) Alex Treviño and Francisco Romero (
HOU -- Spanish ) Charley Steiner and Rick Monday ( LAD -- English ) Jaime Jarrín and Jorge Jarrín ( LAD -- Spanish ) Richard Choi and Chong Ho Yim ( LAD --
Korean ) World Series Program ← 2016 World Series The 2017 World Series was the championship series of Major League Baseball 's ( MLB ) 2017 season .
</item 2>

<item 3>
Game seven
2006 NLCS St. Louis Cardinals New York Mets 3 -- 1 Shea Stadium , Flushing , Queens , New York Last postseason game at Shea Stadium . Yadier Molina hits a two -
run homer in the top of the ninth and Adam Wainwright strikes out Carlos Beltrán in the bottom of the ninth with the bases loaded to send the Cardinals to the
World Series where they would beat Detroit in five games . Most recent game seven in either LCS to be won by the road team . 2007 ALCS Boston Red Sox Cleveland
Indians 11 -- 2 Fenway Park , Boston , Massachusetts Boston overcomes a 3 - games - to - 1 deficit to win the pennant and would win the second World Series
championship in four years . Like four years ago , the result is a sweep , this time over the Colorado Rockies . 2008 ALCS Tampa Bay Rays Boston Red Sox 3 -- 1
Tropicana Field , St. Petersburg , Florida Matt Garza pitches Tampa Bay to its first American League Championship . The Rays would end up losing to the
Philadelphia Phillies in five games . 2012 NLCS San Francisco Giants St.
</item 3>

<item 4>
2017 World Series
The series is officially known as the 2017 World Series Presented by YouTube TV . This sponsorship includes logo branding in - stadium and on official digital
properties , as well as commercial inventory during Fox 's telecasts of the games . See also ( edit ) Baseball portal Los Angeles portal Houston portal 2017
Korean Series 2017 Japan Series Notes ( edit ) Jump up ^ Except 1904 and 1994 , when the World Series was not held References ( edit ) Jump up ^ Macklin ,
Oliver ( October 24 , 2017 ) . `` Davis named chief of World Series ump crew '' . Major League Baseball . Retrieved October 24 , 2017 . Jump up ^ Spangler ,
Todd ( October 4 , 2017 ) . `` YouTube TV Swings for 2017 World Series Hits in MLB Pact '' . Variety . Retrieved November 2 , 2017 . We are just a week away
from the World Series presented by YouTube TV ^ Jump up to : Kramer , Daniel ( October 13 , 2017 ) . `` Overview of World Series home - field advantage '' .
Major League Baseball .
</item 4>

<item 5>
2017 World Series
October 25 , 2017 , 5 : 17 pm ( PDT ) at Dodger Stadium in Los Angeles , California , 93 ° F ( 34 ° C ) , clear Team 5 6 7 8 9 10 11 Houston 0 0 0 0 0 0 7 14
Los Angeles 0 0 0 0 0 0 0 6 5 0 WP : Chris Devenski ( 1 -- 0 ) LP : Brandon McCarthy ( 0 -- 1 ) Home runs : HOU : Marwin González ( 1 ) , José Altuve ( 1 ) ,
Carlos Correa ( 1 ) , George Springer ( 1 ) LAD : Joc Pederson ( 1 ) , Corey Seager ( 1 ) , Yasiel Puig ( 1 ) , Charlie Culberson ( 1 ) Attendance : 54,293 The
starting pitchers for Game 2 were Rich Hill for the Dodgers and Justin Verlander for the Astros . The Astros scored first when Bregman drove in Josh Reddick
with a hit in the third inning .
</item 5>

<item 6>
2017 World Series
J. Pierzynski Harold Reynolds Frank Robinson Ken Singleton John Smoltz Jeff Torborg Tom Verducci Guest commentators Bret Boone David Cone Terry Francona Luis
Gonzalez Ozzie Guillén Al Leiter David Ortiz A.J. Pierzynski Lou Piniella Jimmy Rollins Nick Swisher Field reporters Erin Andrews Curt Menefee Chris Myers Ken
Rosenthal Studio hosts Greg Amsinger Kevin Burkhardt Chip Caray Brian Kenny Keith Olbermann Patrick O'Neal Chris Rose Rob Stone Jeanne Zelasko Studio analysts
Eric Byrnes Keith Hernandez Raúl Ibañez Gabe Kapler Kevin Kennedy Kevin Millar C.J. Nitkowski Dan Plesac Billy Ripken Pete Rose Mark Sweeney Frank Thomas Mitch
Williams Dontrelle Willis Dave Winfield Lore The Flip Play ( 2001 ) Steve Bartman ( 2003 ) Yankees -- Red Sox rivalry The 53 - Minute 7th Inning ( 2015 )
Regular season 1998 Major League Baseball home run record chase Philip Humber 's perfect game ( 2012 ) World Series games The Last Night of the Yankee Dynasty (
2001 ) Game 6 of the 2011 World Series Walk -
</item 6>

<item 7>
2017 World Series
Losing player 's share : $259,722.14 . Broadcasting ( edit ) Television ( edit ) Fox broadcast the series in the United States , with Joe Buck serving as the
play - by - play announcer , along with John Smoltz as color commentator and Ken Rosenthal and Tom Verducci as field reporters . Kevin Burkhardt hosted the
pregame shows , joined by analysts Keith Hernandez , David Ortiz , Alex Rodriguez , and Frank Thomas . Outside the United States , MLB International televised
the series , with Matt Vasgersian on play - by - play and Buck Martinez doing color commentary . After Game 7 , Correa proposed to his girlfriend , 2016 Miss
Texas USA winner Daniella Rodríguez , on live television during a postgame interview conducted by Rosenthal . She accepted . Ratings ( edit ) Downtown Houston
skyline during the 2017 World Series Further information : World Series television ratings This series turned out to be the 3rd highest rated since 2005 ,
trailing only the 2009 World Series and the 2016 World Series . For the second straight year , Game 5 beat out NBC Sunday Night Football in ratings .
</item 7>

<item 8>
Game seven
1966 1967 1968 1969 1970 1971 1972 1973 1976 1977 1978 1979 1980s -- 1990s 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999
2000s -- 2010s 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series champions Most
Valuable Players Starting pitchers Babe Ruth Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise ) Broadcasters TV
ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7 1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series Category : World
Series Stanley Cup Finals Stanley Cup awarded on challenge basis 1893 --
</item 8>

<item 9>
2017 World Series
AL Division Series 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 NL Division Series 1998 1999 2000 2001 2002
2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 AL Wild Card Game 2012 2013 2014 2015 2016 2017 2018 NL Wild Card Game 2012 2013 2014 2015
2016 2017 2018 All - Star Game 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 World Series 1998 1999 2000 2001
2002
</item 9>

<item 10>
2017 World Series
2017 World Series - wikipedia 2017 World Series Jump to : navigation , search 2017 World Series Team ( Wins ) Manager ( s ) Season Houston Astros ( 4 ) A.J.
Hinch 101 -- 61 (. 623 ) Los Angeles Dodgers ( 3 ) Dave Roberts 104 -- 58 (. 642 ) Dates October 24 -- November 1 MVP George Springer ( Houston ) Umpires Phil
Cuzzi ( Games 1 -- 2 ) , Gerry Davis ( crew chief ) , Laz Díaz , Dan Iassogna , Bill Miller , Paul Nauert , Mark Wegner ( Games 3 -- 7 ) ALCS Houston Astros
defeated New York Yankees , 4 -- 3 NLCS Los Angeles Dodgers defeated Chicago Cubs , 4 -- 1 Broadcast Television Fox Fox Deportes MLB International TV announcers
Joe Buck , John Smoltz , Ken Rosenthal , and Tom Verducci ( Fox ) Rolando Nichols , Carlos Álvarez , Edgar Gonzalez ,
</item 10>

<item 11>
Game seven
1997 Florida Marlins Cleveland Indians 3 -- 2 F / 11 Pro Player Stadium , Miami Gardens , Florida Florida becomes the first wild card team to win the World
Series . The Marlins rallied for one run in the bottom of the ninth to tie and won in the eleventh on an Édgar Rentería RBI single off Charles Nagy . 2001
Arizona Diamondbacks New York Yankees 3 -- 2 Bank One Ballpark , Phoenix , Arizona Arizona becomes the fastest expansion team to win the World Series , rallying
for two runs in the bottom of the ninth for a come - from - behind win , capped off by Luis Gonzalez hitting the winning RBI single off closer Mariano Rivera .
The home team won every game of the series . 2002 Anaheim Angels San Francisco Giants 4 -- 1 Edison International Field , Anaheim , California Both World Series
teams were wild card entrants into the playoffs . John Lackey became the second rookie pitcher to win a World Series game seven . 2011 St. Louis Cardinals Texas
Rangers 6 -- 2 Busch Stadium , St.
</item 11>

<item 12>
2017 World Series
1997 1998 1999 2000s -- 2010s 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series
champions Most Valuable Players Starting pitchers Babe Ruth Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise )
Broadcasters TV ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7 1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series
Category : World Series Fox Major League Baseball Related programs The Cheap Seats ( 2010 -- 2011 ) MLB Whiparound Major League Baseball Game of the Week
Thursday Night Baseball ( 1997 -- 2001 ) This Week in Baseball ( 2000 -- 2011 ) Related articles DirecTV N3D FoxBox FoxTrax Scooter Television contracts ( cable
) MLB Network World Series television ratings National coverage Fox ( 1996 -- present ) FS1 ( 2014 -- present
</item 12>

<item 13>
2005 World Series
1977 1978 1979 1980s -- 1990s 1980 1981 1982 1984 1985 1986 1988 1989 1990 1991 1992 1993 1994 1995 1997 1998 1999 2000s -- 2010s 2000 2001 2002 2003 2005 2006
2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 See also Pre-World Series champions World Series champions Most Valuable Players Starting pitchers Babe Ruth
Award Commissioner 's Trophy World Series ring Appearances Streaks Droughts Series ( by franchise ) Broadcasters TV ratings ALCS NLCS ALDS NLDS ALWC NLWC Game 7
1989 Loma Prieta earthquake Dauvray Cup Temple Cup Chronicle - Telegraph Cup Book : World Series Category : World Series Chicago White Sox Based in Chicago ,
</item 13>

<item 14>
Game seven
Jump up ^ `` 2001 World Series '' . MLB.com . Retrieved January 30 , 2009 . Jump up ^ `` 2002 World Series '' . MLB.com . Retrieved January 30 , 2009 . Jump up
^ `` 2011 World Series '' . MLB.com . Retrieved October 15 , 2013 . Jump up ^ `` 2014 World Series '' . MLB.com . Retrieved October 29 , 2014 . Jump up ^ ``
2016 World Series '' . MLB.com . Retrieved November 2 , 2017 . Jump up ^ Bastian , Jordan ; Muskat , Carrie ( November 2 , 2016 ) . `` Cubs are heavy wait
champions ! '' . Cleveland : Major League Baseball Advanced Media . Retrieved November 2 , 2016 . Jump up ^ McTaggart , Brian ; Gurnick , Ken ( November 2 ,
2017 ) . `` Houston Strongest ! Astros rule the World '' . Major League Baseball Advanced Media . Retrieved November 6 , 2017 .
</item 14>

<item 15>
2017 World Series
1998 -- 2001 ) Jon Miller ( 1998 -- 2010 ) Dan Shulman ( 2002 -- present ) Gary Thorne ( 2008 -- 2009 ) Jon Sciambi ( 2010 -- present ) Analysts Kevin Kennedy (
1998 ) Dave Campbell ( 1999 -- 2010 ) Chris Singleton ( 2011 -- present ) Studio hosts Joe D'Ambrosio ( 1998 -- 2007 ) Marc Kestecher ( 2008 -- present ) AL
Championship Series 1998 1999 2000 2001 2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 NL Championship Series 1998 1999 2000 2001
2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 AL Division Series 1998 1999 2000 2001 2002
</item 15>

<item 16>
2017 World Series
The 113th edition of the World Series , it was played between October 24 and November 1 . The series was a best - of - seven playoff between the National League
( NL ) champion Los Angeles Dodgers and the American League ( AL ) champion Houston Astros . It was sponsored by the internet television service YouTube TV and
officially known as the World Series presented by YouTube TV . The Astros defeated the Dodgers , four games to three , to win their first World Series in
franchise history , and the first team from Texas to do so . Both teams set a World Series record with a combined total of 25 home runs throughout the entire
series , including a team record 15 home runs by the Astros , and hit a combined total of eight home runs in Game 2 to set the single game World Series mark .
Houston outfielder George Springer was named as the World Series Most Valuable Player ( MVP ) after hitting five home runs in the series to tie a World Series
record with Reggie Jackson in 1977 and Dodgers ' 2017 World Series representative Chase Utley in 2009 when he played for the Philadelphia Phillies .
</item 16>

<item 17>
2017 World Series
Seattle Texas NL East Atlanta Miami NY Mets Philadelphia Washington NL Central Chi Cubs Cincinnati Milwaukee Pittsburgh St. Louis NL West Arizona Colorado LA
Dodgers San Diego San Francisco 2017 MLB draft 2017 All - Star Game 2017 MLB Little League Classic Players Weekend 2017 World Series Houston Astros 2017 World
Series champions 1 Carlos Correa 2 Alex Bregman 3 Cameron Maybin 4 George Springer ( World Series MVP ) 9 Marwin González 10 Yuli Gurriel 11 Evan Gattis 15
Carlos Beltrán 16 Brian McCann 21 Derek Fisher 22 Josh Reddick 27 José Altuve ( AL MVP ) 30 Juan Centeno 31 Collin McHugh 35 Justin Verlander ( ALCS MVP ) 36
Will Harris 41 Brad Peacock 43 Lance McCullers Jr . 44 Luke Gregerson 46 Francisco Liriano 47 Chris Devenski 50 Charlie Morton 53 Ken Giles 59 Joe Musgrove 60
Dallas Keuchel Manager 14 A.J.
</item 17>

<item 18>
2017 World Series
Sports Business Journal . Retrieved October 4 , 2017 . External links ( edit ) 2017 World Series at Baseball Reference 2017 Major League Baseball postseason
Part of the 2017 Major League Baseball season World Series American League Championship Series National League Championship Series American League Division
Series National League Division Series American League Wild Card Game National League Wild Card Game American League teams Boston Red Sox Cleveland Indians
Houston Astros Minnesota Twins New York Yankees National League teams Arizona Diamondbacks Chicago Cubs Colorado Rockies Los Angeles Dodgers Washington
Nationals World Series No World Series was held in 1904 because the NL champions refused to participate ; no World Series was held in 1994 due to a players '
strike . 1900s -- 1910s 1900 1901 1902 1903 1904 1905 1906 1907 1908 1909 1910 1911 1912 1913 1914 1915 1916 1917 1918 1919 1920s -- 1930s 1920 1921 1922 1923
1924 1925 1926 1927 1928 1929
</item 18>

<item 19>
2017 World Series
1999 2000 2001 2002 2003 2005 2006 2015 2017 2019 2021 NL Division Series 1998 2000 2001 2002 2003 2005 2006 2014 2016 2018 2020 All - Star Game 1997 1999 2001
2002 2003 2005 2006 2007 2008 2009 2011 2012 2013 2014 2015 2016 2017 2018 2019 2020 2021 Music `` At Last '' `` Con te partirò '' `` Golden Autumn Day '' ``
The Golden Age '' `` Here Comes the Sun '' `` Na Na Hey Hey Kiss Him Goodbye '' `` On Top '' `` The Rising '' Scott Schreer `` The Scientist '' `` Stuck in a
Moment You Ca n't Get Out Of '' `` Time of Your Life '' `` Walk On '' Major League Baseball on ESPN Radio Play - by - play Charley Steiner ( 1998 -- 2001 ) Jon
Miller ( 1998 -- 2010 ) Dan
</item 19>

<item 20>
2017 World Series
October 28 , 2017 , 7 : 20 pm ( CDT ) at Minute Maid Park in Houston , Texas , 67 ° F ( 19 ° C ) , roof closed Team 5 6 7 8 9 Los Angeles 0 0 0 0 0 0 0 5 6 7 0
Houston 0 0 0 0 0 0 0 0 WP : Tony Watson ( 1 -- 0 ) LP : Ken Giles ( 0 -- 1 ) Home runs : LAD : Joc Pederson ( 2 ) HOU : George Springer ( 2 ) , Alex Bregman (
2 ) Attendance : 43,322 The starting pitchers for Game 4 were Alex Wood for the Dodgers and Charlie Morton for the Astros . Springer homered off Wood in the
bottom of the sixth for the first run of the ballgame . It was the only hit Wood allowed in ​ 5 ⁄ innings pitched in the game . Forsythe drove in Cody Bellinger
to tie the game in the top of the seventh .
</item 20>
=== END ITEM id=940b896a6a56e1d0 ===

=== ITEM id=00c86ce8227d5539 ===
Gold sentences and facts:
Sentence 0: ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night Countdown served by Applebee 's .
  Fact 0.0: ESPN Monday Night Football is abbreviated as MNF.
  Fact 0.1: ESPN Monday Night Football is also known as ESPN Monday Night Football on ABC for rare live special broadcast.
  Fact 0.2: ESPN Monday Night Football is a live television broadcast of weekly National Football League (NFL) games.
  Fact 0.3: ESPN Monday Night Football airs on ESPN in the United States.
  Fact 0.4: From 1970 to 2005, Monday Night Football aired on sister broadcast network ABC.
  Fact 0.5: Monday Night Football is one of the longest-running prime time programs ever on commercial network television.
  Fact 0.6: Monday Night Football is, along with Hallmark Hall of Fame and the Walt Disney anthology television series, one of the longest-running prime time programs ever on commercial network television.
  Fact 0.7: Monday Night Football is one of the highest-rated programs, particularly among male viewers.
  Fact 0.8: Monday Night Football is preceded on air by Monday Night Countdown.
  Fact 0.9: Monday Night Countdown is served by Applebee's.
Sentence 1: ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986 ) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011 -- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 -- present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown External links Website espn.go.com/nfl/mnf
  Fact 1.0: ESPN Monday Night Football has the genre NFL game telecasts.
  Fact 1.1: ESPN Monday Night Football was created by Roone Arledge.
  Fact 1.2: Chet Forte directed ESPN Monday Night Football from 1970 to 1986.
  Fact 1.3: Larry Kamm directed ESPN Monday Night Football in 1987.
  Fact 1.4: Craig Janoff directed ESPN Monday Night Football from 1988 to 1999.
  Fact 1.5: Drew Esocoff directed ESPN Monday Night Football from 2000 to 2005.
  Fact 1.6: Chip Dean has directed ESPN Monday Night Football from 2006 to the present.
  Fact 1.7: The commentators of ESPN Monday Night Football are Sean McDonough and Lisa Salters.
  Fact 1.8: The studio hosts of ESPN Monday Night Football are Suzy Kolber, Steve Young, Randy Moss, Matt Hasselbeck and Charles Woodson.
  Fact 1.9: The opening theme 'Score' by Bob's Band was used from 1970 to 1975.
  Fact 1.10: The opening theme 'All My Rowdy Friends Are Here on Monday Night' by Hank Williams, Jr. was used from 1989 to 2011 and again from 2017 to the present.
  Fact 1.11: The opening theme 'Heavy Action' by Johnny Pearson was used from 1976 to 1988 and from 2011 to 2016.
  Fact 1.12: 'Heavy Action' was used as the secondary theme from 1989 to 2011 and again from 2017 to the present.
  Fact 1.13: The country of origin of ESPN Monday Night Football is the United States.
  Fact 1.14: The original language of ESPN Monday Night Football is English.
  Fact 1.15: ESPN Monday Night Football has had 47 NFL seasons.
  Fact 1.16: ESPN Monday Night Football has had 718 games as episodes.
  Fact 1.17: Norby Williamson has been executive producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.18: Roger Lewin and Jay Rothman were producers of ESPN Monday Night Football.
  Fact 1.19: Suzy Kolber is an uncredited producer of ESPN Monday Night Football from 2006 to the present.
  Fact 1.20: ESPN Monday Night Football game telecasts are located at various NFL stadiums.
  Fact 1.21: ESPN Monday Night Football studio segments are produced at ESPN Center in Bristol, Connecticut.
  Fact 1.22: ESPN Monday Night Football uses a multi-camera setup.
  Fact 1.23: ESPN Monday Night Football has a running time of 3 to 4 hours.
  Fact 1.24: The National Football League is a production company of ESPN Monday Night Football.
  Fact 1.25: ABC Sports was a production company of ESPN Monday Night Football from 1970 to 2005.
  Fact 1.26: ESPN was a production company of ESPN Monday Night Football from 2006 to the present.
  Fact 1.27: The original network of ESPN Monday Night Football was ABC from 1970 to 2005.
  Fact 1.28: The original network of ESPN Monday Night Football is ESPN from 2006 to the present.
  Fact 1.29: ESPN Monday Night Football was broadcast in 480i (SDTV) picture format from 1970 to 2010.
  Fact 1.30: ESPN Monday Night Football was broadcast in 480i (16:9 SDTV) picture format from 2011 to the present.
  Fact 1.31: ESPN Monday Night Football was broadcast in 720p (HDTV) picture format from 2011 to the present.
  Fact 1.32: ESPN Monday Night Football originally released on September 21, 1970.
  Fact 1.33: ESPN Monday Night Football has been released from September 21, 1970 to the present.
  Fact 1.34: The related show of ESPN Monday Night Football is Monday Night Countdown.
  Fact 1.35: The website of ESPN Monday Night Football is espn.go.com/nfl/mnf.

Retrieved items:
<item 1>
Monday Night Football
of seasons 47 ( NFL seasons ) No. of episodes 718 ( games ) Production Executive producer ( s ) Norby Williamson ( 2006 -- present ) Producer ( s ) Roger Lewin
Jay Rothman Suzy Kolber ( uncredited ; 2006 -- present ) Location ( s ) Various NFL stadiums ( game telecasts ) ESPN Center , Bristol , Connecticut ( studio
segments ) Camera setup Multi-camera Running time 3 - 4 hours Production company ( s ) National Football League ABC Sports ( 1970 -- 2005 ) ESPN ( 2006 --
present ) Release Original network ABC ( 1970 -- 2005 ) ESPN ( 2006 -- present ) Picture format 480i ( SDTV ) ( 1970 -- 2010 ) , 480i ( 16 : 9 SDTV ) ( 2011 --
present ) , 720p ( HDTV ) ( 2011 -- present ) Original release September 21 , 1970 ( 1970 - 09 - 21 ) -- present Chronology Related shows Monday Night Countdown
External links Website espn.go.
</item 1>

<item 2>
Monday Night Football
go.com/nfl/mnf ESPN Monday Night Football ( abbreviated as MNF and also known as ESPN Monday Night Football on ABC for rare live special broadcast ) is a live
television broadcast of weekly National Football League ( NFL ) games on ESPN in the United States . From 1970 to 2005 , it aired on sister broadcast network
ABC . Monday Night Football was , along with Hallmark Hall of Fame and the Walt Disney anthology television series , one of the longest - running prime time
programs ever on commercial network television , and one of the highest - rated , particularly among male viewers . MNF is preceded on air by Monday Night
Countdown served by Applebee 's . Monday Night Football is also broadcast in Canada on TSN and RDS , and in most of Europe . On September 7 , 2013 , the NFL
announced that British Eurosport would show Monday Night Football games live in the United Kingdom for the 2013 and 2014 seasons . The telecasts are also seen
in most of Australia on ESPN Australia , in Portugal on SportTV 3 and SportTV HD and on TV 2 Sport in Denmark , and in some other regions of the world outside
the U.S.
</item 2>

<item 3>
Monday Night Football
Monday Night Football - Wikipedia Monday Night Football Jump to : navigation , search For other uses , see Monday Night Football ( disambiguation ) . `` NFL on
ESPN '' redirects here . For the program aired between 1987 and 2005 , see ESPN Sunday Night Football . An automated process has detected links on this page on
the local or global blacklist . If the links are appropriate you may request whitelisting by following these instructions ; otherwise consider removing or
replacing them with more appropriate links . ( To hide this tag , set the `` invisible '' field to `` true '' ) List of blacklisted links : ( show )
http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \. com \ b on the global blacklist
https://web.archive.org/web/20131224083130/http://nfllabor.files.wordpress.com/2013/12/week-161.pdf Triggered by \ bfiles \. wordpress \.
</item 3>

<item 4>
Monday Night Football
The layout is standard , with teams on the background of their color , with timeout indicators also displaying in team colors . Experimentally , the score bar
`` auto - hides '' itself during plays , though it is shown permanently during the final two minutes of each half and , if necessary , overtime . This is also
the first time that ESPN has used the full 16 : 9 frame for its NFL graphics . Scoring records ( edit ) See also : List of Monday Night Football results ( 1970
-- 89 ) , List of Monday Night Football results ( 1990 -- 2009 ) , and List of Monday Night Football results ( 2010 -- present ) Most points 59 -- Philadelphia
Eagles , November 15 , 2010 vs. Washington Redskins 55 -- Indianapolis Colts , October 31 , 1988 vs. Denver Broncos 52 -- San Francisco 49ers , December 23 ,
1991 vs. Chicago Bears 52 -- San Diego Chargers , December 20 , 1982 vs. Cincinnati Bengals 51 -- New Orleans Saints , November 24 , 2008 vs.
</item 4>

<item 5>
NBC Sunday Night Football
-- 1989 1990 -- 2009 2010 -- present Sunday Night Football ESPN NBC TNT Results ESPN NBC TNT Pregame TV programs The NFL Today CBS Fox NFL Sunday ESPN Sunday
NFL Countdown Monday Night Countdown NBC The NFL on NBC pregame show Football Night in America NFL Network List of programs NFL AM NFL Classics NFL GameDay NFL
Replay NFL Total Access The Timeline Thursday Night Football Results ( 2006 -- present ) 2007 New England Patriots -- New York Giants game Miracle in Motown NFL
Films TV programs Football Follies A Football Life Full Color Football Hard Knocks Inside the NFL NFL Dream Season NFL Films Game of the Week NFL 's Greatest
Games NFL Matchup NFL Top 10 NFL Top 100 Other TV programs Finding Giants Football Sidelines Football This Week NFL Live NFL Primetime Pro Football Highlights
The NFL Show / NFL This Week Radio broadcast partners Compass Media ESPN Sports USA Westwood One Defunct networks Mutual NBC Secondary partners Absolute Radio
90s ( UK ) NFL Game Pass Sirius XM TSN Radio ( Canada ) Local broadcasters Buffalo Bills Radio Network Cincinnati Bengals Radio Network Cleveland Browns Radio
Network Dallas Cowboys Radio Network Denver Broncos broadcasters Detroit Lions Radio Network Packers Radio Network Jaguars Radio Network New England Patriots
Radio Network New York Giants Radio
</item 5>

<item 6>
Monday Night Football
In 2016 , for the opening week Monday night game ( the second in a doubleheader ) between the Los Angeles Rams and San Francisco 49ers , the ABC - owned
stations in both markets ( KABC - TV and KGO - TV ) would broadcast World News Tonight and DWTS in their live Eastern Time Zone slots , thus airing at 3 : 30
and 5pm PT respectively . Commentators ( edit ) Main article : List of Monday Night Football commentators Foreign - language versions ( edit ) Spanish version (
edit ) Since 2006 , a Spanish - language telecast is also broadcast on ESPN Deportes , the Spanish version of ESPN and on ESPN Latin América featuring NBA and
NFL play - by - play announcer Álvaro Martín , Super Bowl winner Raul Allegre as color commentator and John Sutcliffe as the field reporter . This is the same
crew of La NFL Dominical , the Spanish version of ESPN Sunday Night Football , until 2005 . The announcers of the second game of the 2006 doubleheader were
Eduardo Varela ( play - by - play ) , Robert Abramowitz ( color ) and Georgina Ruiz Sandoval ( field reporter ) .
</item 6>

<item 7>
Monday Night Football
From 2003 to 2005 , one game was played on Thursday and another Monday under the Monday Night Football banner . Starting in 2006 , when the series moved to
cable , two games are played on the opening Monday night to capitalize on fan interest during `` NFL Kickoff Weekend '' . Monday night games early in the season
are often highly anticipated since records are new , teams usually are showcasing fresh talent and potential , and storylines coming into the season are often
played out as fans try to see if these hyped teams are up to form . Since no one knows during the first month of the season if a team is indeed good , or will
rebound from a difficult start , interest is usually high for the first few weeks of the MNF season . Since the MNF schedule is set in April and can not be
changed , the league and network can not guarantee a late season matchup will have any significance or be highly anticipated .
</item 7>

<item 8>
Monday Night Football
6 2016 summary 2.2. 7 2017 summary 3 Theme music 4 Digital on - screen graphics 4.1 1997 -- 2005 4.2 2006 -- present 5 Scoring records 6 Scheduling on local
stations 7 Commentators 8 Foreign - language versions 8.1 Spanish version 8.2 Portuguese version 9 Radio broadcasts 10 Nielsen ratings 11 Additional NFL game
rights 11.1 Playoff games 11.2 Pro Bowl 12 See also 13 Footnotes 14 References 15 Further reading 16 External links Overview ( edit ) This section needs
expansion . You can help by adding to it . ( November 2010 ) See also : History of Monday Night Football After 45 seasons , there now have been a total of 730
games televised by the Monday Night Football franchise . Scheduling problems ( edit ) To avoid any scheduling unfairness where , just before the first playoff
game , a team may have five days off and others six , there is no Monday night game during the final week of the regular season .
</item 8>

<item 9>
Monday Night Football
Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy Action '' `` Start Me Up '' `` The Party 's Over '' Yearly results Monday night NFL
games prior to 1970 1970 -- 1989 1990 -- 2009 2010 -- present National Football League on television and radio Broadcast partners ABC ( AFL ) CBS Fox NBC
Defunct networks DuMont Sports Network Monday Night Football History Monday Night Countdown Results Games prior to 1970 1970 -- 1989 1990 -- 2009 2010 --
present Sunday Night Football ESPN NBC TNT Results ESPN NBC TNT Pregame TV programs The NFL Today CBS Fox NFL Sunday ESPN Sunday NFL Countdown Monday Night
Countdown NBC The NFL on NBC pregame show Football Night in America NFL Network List of programs NFL AM NFL Classics NFL GameDay NFL Replay NFL Total Access The
Timeline Thursday Night Football Results ( 2006 -- present ) 2007 New England Patriots -- New York Giants game Miracle in Motown NFL Films TV programs Football
Follies A Football Life Full Color Football Hard Knocks Inside the NFL NFL Dream Season NFL Films Game of the Week NFL 's Greatest Games NFL Matchup NFL Top 10
NFL Top 100 Other
</item 9>

<item 10>
Monday Night Football
Numbers ( retired ) Hall of Fame Lore Nicknames AFL Merger International Foreign players London Toronto Bills Series List of games played outside the U.S. Media
TV NFL Network Radio Management Council Competition Committee Collective Bargaining Agreement NFLPA Player conduct Suspensions Player misconduct Combine Draft
Training camp Rivalries NFL Foundation Tied games Canceled games Lockouts Controversies Cheerleading Mascots Color Rush NFL on ABC Related programs Monday Night
Football ESPN Sunday Night Football American Football League on ABC Pro Football Highlights Non-NFL programs College Football on ABC USFL on ABC World League of
American Football on ABC Related articles History of Monday Night Football NFL on television ( history ) Monday Night Mayhem ( film ) ABC Monday Night Football
( video game ) Super Bowl TV ratings ( lead - out programs ) Chicago Bears ( home games ) 1953 1954 1955 Chicago Cardinals ( home games ) 1953 1954 1955 Los
Angeles Rams ( Pacific Time Zone affiliates ) 1955 San Francisco 49ers ( Pacific Time Zone affiliates ) 1955 Washington Redskins ( home games ) 1954
Commentators AFL All - Star Game American Bowl Pro Bowl World Bowl Postseason commentators AFL Championship Game NFL Championship Game Super Bowl Lore televised
by ABC `` Body Bag
</item 10>

<item 11>
Monday Night Football
of the Week NFL 's Greatest Games NFL Matchup NFL Top 10 NFL Top 100 Other TV programs Finding Giants Football Sidelines Football This Week NFL Live NFL
Primetime Pro Football Highlights The NFL Show / NFL This Week Radio broadcast partners Compass Media ESPN Sports USA Westwood One Defunct networks Mutual NBC
Secondary partners Absolute Radio 90s ( UK ) NFL Game Pass Sirius XM TSN Radio ( Canada ) Local broadcasters Buffalo Bills Radio Network Cincinnati Bengals
Radio Network Cleveland Browns Radio Network Dallas Cowboys Radio Network Denver Broncos broadcasters Detroit Lions Radio Network Packers Radio Network Jaguars
Radio Network New England Patriots Radio Network New York Giants Radio Network New York Jets broadcasters Oakland Raiders broadcasters Pittsburgh Steelers Radio
Network Titans Radio Network Broadcasters by event NFL Draft Pro Bowl Pre-AFL -- NFL merger AFL All - Star Game AFL Championship Game NFL Championship Game
Playoff Bowl Postseason events AFC Championship Game NFC Championship Game Super Bowl ( lead - out programs ) International events American Bowl World Bowl TV
technology 1st & Ten ( graphics system ) FoxBox Instant replay NFL Sunday Ticket NFL Game Pass Telestrator Wiping Other TV information Announcerless Game
Canadian broadcasts History Doubleheader ( television ) Super Bowl TV ratings ( lead - out programs ) TV markets Fox affiliate switches of 1994 ( Repercussions
</item 11>

<item 12>
Monday Night Football
The Kansas City Chiefs defeated the Houston Texans 30 -- 0 . The ESPN / ABC simulcast continued for the 2016 season as well . Pro Bowl ( edit ) ABC televised
the Pro Bowl from 1975 to 1987 , and again from 1995 to 2003 . As part of their 2011 rights agreement , ESPN was given the exclusive rights to the Pro Bowl from
2015 through 2022 . Starting in 2018 , it will be simulcast on ABC . See also ( edit ) NFL on CBS Fox NFL NBC Sunday Night Football Monday night games before
1970 Monday Night Mayhem , a 2002 television film about the origin of Monday Night Football Footnotes ( edit ) Jump up ^ Does not include the game on December 3
, 1978 , which occurred on a Sunday , but was televised by ABC 's Monday Night Football television crew . References ( edit ) Jump up ^ `` British Eurosport to
air NFL 's Monday Night Football in UK '' . NFL UK . September 7 , 2013 . Retrieved September 7 , 2013 .
</item 12>

<item 13>
NBC Sunday Night Football
Cavalcade of Sports Hambletonian The ' Lights MLB Game of the Week MLB on NBC Major League Baseball : An Inside Look MLS on NBC NBA on NBC NBA Showtime NBC
College Football Game of the Week Sportsworld Parent : NBCUniversal NFL on NBC Related programs The NFL on NBC pregame show ( Football Night in America ) NBC
Sunday Night Football NFL on NBC Radio Thursday Night Football ( 2016 -- present ) College football programs College Football on NBC ( Notre Dame ) College
Football on USA Other pro football programs Arena Football League on NBC Canadian Football League World League of American Football on USA XFL on NBC Related
articles NFL on television ( history ) Primary television stations Super Bowl TV ratings ( lead - out programs ) American Football League 1965 1966 1967 1968
1969 Baltimore Colts 1960 1961 Pittsburgh Steelers 1960 1961 Prime - time results Monday night NFL games prior to 1970 Sunday Night Football results ( 2006 -
present ) Commentators AFC Championship Game Commentator pairings Pro Bowl Pregame show panelists Super Bowl Pre-AFL -- NFL merger AFL Championship Game AFL All
- Star Game NFL Championship Game Preseason games American Bowl Lore 1982 CFL season
</item 13>

<item 14>
Super Bowl XXXVII
League on ABC Pro Football Highlights Non-NFL programs College Football on ABC USFL on ABC World League of American Football on ABC Related articles History of
Monday Night Football NFL on television ( history ) Monday Night Mayhem ( film ) ABC Monday Night Football ( video game ) Super Bowl TV ratings ( lead - out
programs ) Chicago Bears ( home games ) 1953 1954 1955 Chicago Cardinals ( home games ) 1953 1954 1955 Los Angeles Rams ( Pacific Time Zone affiliates ) 1955
San Francisco 49ers ( Pacific Time Zone affiliates ) 1955 Washington Redskins ( home games ) 1954 Commentators AFL All - Star Game American Bowl Pro Bowl World
Bowl Postseason commentators AFL Championship Game NFL Championship Game Super Bowl Lore televised by ABC `` Body Bag Game '' Death of John Lennon Brett Favre
wins one for his father `` Monday Night Miracle '' Montana outduels Elway `` Snowball Game '' Joe Theismann 's career - ending sack `` The Night That Courage
Wore Orange '' World Bowl ' 91 Postseason lore `` Music City Miracle '' `` One Yard Short '' `` Wide Right '' Music Charles Fox Edd Kalehoff Johnny Pearson Hank
Williams , Jr .
</item 14>

<item 15>
Monday Night Football
wordpress \. com \ b on the global blacklist ESPN Monday Night Football Genre NFL game telecasts Created by Roone Arledge Directed by Chet Forte ( 1970 -- 1986
) Larry Kamm ( 1987 ) Craig Janoff ( 1988 -- 1999 ) Drew Esocoff ( 2000 -- 2005 ) Chip Dean ( 2006 -- present ) Presented by Commentators : Sean McDonough Lisa
Salters Studio hosts : Suzy Kolber Steve Young Randy Moss Matt Hasselbeck Charles Woodson Opening theme `` Score '' by Bob 's Band ( 1970 -- 1975 ) `` All My
Rowdy Friends Are Here on Monday Night '' by Hank Williams , Jr. ( 1989 -- 2011 ; 2017 -- present ) `` Heavy Action '' by Johnny Pearson ( 1976 -- 1988 ; 2011
-- 2016 ) ( used as secondary theme from 1989 to 2011 and again from 2017 -- present ) Country of origin United States Original language ( s ) English No. of
seasons 47 ( NFL seasons ) No.
</item 15>

<item 16>
NBC Sunday Night Football
Danny Seo Give The Champion Within with Lauren Thompson Upcoming A.P. Bio ( 2018 ) The Awesome Show ( TBA ) Champions ( 2018 ) Genius Junior ( 2018 ) Good Girls
( 2018 ) Making It ( TBA ) The Reaper ( TBA ) Reverie ( 2018 ) Rise ( 2018 ) Football Night in America Studio Dan Patrick - Host Tony Dungy - Analyst Rodney
Harrison - Analyst Peter King - NFL Insider Mike Florio - NFL Insider Game site Mike Tirico - Pregame Host Al Michaels - Play - by - Play Cris Collinsworth -
Pregame Co-host / Color Commentary Michele Tafoya - Sideline Reporter Former Sterling Sharpe John Madden Jerome Bettis Tiki Barber Keith Olbermann Andrea Kremer
Scott Pioli Hines Ward Bob Costas NFL on NBC The NFL on NBC pregame show Football Night in America NBC Sunday Night Football National Football League on
television and radio Broadcast partners ABC ( AFL ) CBS Fox NBC Defunct networks DuMont Sports Network Monday Night Football History Monday Night Countdown
Results Games prior to 1970 1970 -- 1989 1990 -- 2009 2010 -- present Sunday Night Football ESPN
</item 16>

<item 17>
Monday Night Football
1987 -- 2005 ) NFL Draft NFL on ABC Sports Football Sunday on ESPN Radio Studio programs The Blitz Monday Night Countdown NFL Matchup NFL Primetime Sunday NFL
Countdown NFL Live NFL Insiders Other football programs Arena Football League on ESPN CFL on TSN ESPN College Football USFL on ESPN Related articles History of
Monday Night Football NFL on television ( history ) Commentators Sean McDonough Play - by - play TBA Color commentary Lisa Salters Sideline reporter Former
commentators Bonnie Bernstein Mike Ditka Jon Gruden Ron Jaworski Suzy Kolber Tony Kornheiser Michele Tafoya Joe Theismann Mike Tirico Dick Vermeil Steve Young
Lore televised by ESPN ESPN takes over MNF 2005 Saints -- Giants / Cowboys -- Redskins Doubleheader 2006 Bears -- Cardinals Comeback Fail Mary Sunday Night
Football era American Bowl ( 1990 - 2005 ) Fútbol Americano Pro Bowls broadcast on ESPN 1988 1990 1991 1992 1994 2005 2006 2015 2016 2017 2018 Music Edd
Kalehoff Johnny Pearson Hank Williams , Jr . Songs `` All My Rowdy Friends Are Here on Monday Night '' `` Heavy
</item 17>

<item 18>
Monday Night Football
However , the forecasting abilities of the NFL 's scheduling officials have exhibited uncanny proficiency . Many MNF games occurring later in the season feature
at least one team that is either headed to the playoffs or must win the MNF game to clinch a playoff spot . The problem of having a national spotlight game
which during the season 's most critical weeks late in the year probably would not show the most important game of the week was long known by the league and
network . As a result of this , the NFL wished to move the `` Game of the Week '' idea to Sunday nights as to make flex scheduling possible . This was a move
which would ultimately mean the end of Monday Night Football on ABC ( cable games are protected from the NFL 's flexible scheduling rule adopted for the 2006 --
07 season ; the new rule applies only to CBS , Fox , and NBC 's Sunday night games ) . The league currently has no interest in expanding flexible scheduling to
include Monday Night Football , citing the logistical issues of moving games back and forth between Sundays and Mondays . Franchises with the most appearances (
edit ) The franchise with the most Monday night appearances is the Miami Dolphins .
</item 18>

<item 19>
Monday Night Football
As of 2008 , Westwood One was no longer controlled by CBS , but the network retained its NFL broadcast rights . In 2011 , Westwood One was purchased by Dial
Global . Then in 2014 , Dial Global , including Westwood One , was acquired by Cumulus Media . The Spanish - language broadcast is carried on ESPN Deportes
Radio . Nielsen ratings ( edit ) This article needs to be updated . Please update this article to reflect recent events or newly available information . (
December 2016 ) The highest - rated Monday Night Football telecast on ABC was the Miami Dolphins ' victory over the previously undefeated Chicago Bears on
December 2 , 1985 , which drew a national Nielsen rating of 29.6 and a share of 46 . ABC 's lowest - rated MNF game was the St. Louis Rams ' defeat of the Tampa
Bay Buccaneers on October 18 , 2004 , which drew a 7.7 rating . During the 1995 -- 1996 television season , Monday Night Football averaged a 17.1 household
rating . Its main competitor , Murphy Brown on CBS , averaged a 12.3 rating .
</item 19>

<item 20>
Monday Night Football
ISBN 0 - 786 - 42969 - 0 . External links ( edit ) Official website Monday Night Football at TV.com Monday Night Football on IMDb Sports properties of ESPN on
ABC ( formerly ABC Sports ) Current programs College Football / Saturday Night Football NBA on ABC Indianapolis 500 / IndyCar Series Little League World Series
X Games Former programs American Football League ESPN College Basketball on ABC Monday Night Football USFL World League of American Football Major League
Baseball / Monday Night Baseball / Baseball Night in America NASCAR on ESPN NBA Inside Stuff NBA Access with Ahmad Rashad NHL on ABC Olympics PGA Tour on ABC
Monday Night Golf Kentucky Derby Preakness Stakes Belmont Stakes Breeders Cup ABC 's Wide World of Sports FIFA World Cup NASL The American Sportsman Scripps
National Spelling Bee Superstars Battle of the Network Stars ESPN Sports Saturday See also United States sports broadcasting lists ESPN Inc . Executives George
Bodenheimer Edwin Durso Chuck Pagano Norby Williamson U.S.
</item 20>
=== END ITEM id=00c86ce8227d5539 ===
