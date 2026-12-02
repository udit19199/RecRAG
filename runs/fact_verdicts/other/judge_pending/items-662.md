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

This file has 5 items.

=== ITEM id=f3b1a57f31085483 ===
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
The 6,900 - square - metre ( 1.7 - acre ) harbor basin was built from 1897 to 1898 when the section of the canal ( the then branch channel of the Dortmund - Ems
Canal ) , was already flooded . In 1912 , at the colliery port handled 360,096 tonnes of goods . In 1913 the docks expanded . Because of mining subsidence by
1954 the quaywall had to be increased by 2.50 metres ( 8.2 ft ) . In the 1980s , it was leased to Automobil - und Motorbootsport - Club Castrop - Rauxel e . V (
The car and motorboat club of Castrop - Rauxel ) and is used from recreational boating , being no longer used by Ruhrkohle AG , and contains many small boats .
The former mine railway , which starts at the harbour is now a walking and biking trail .
</item 1>

<item 2>
Rhine–Herne Canal
It was widened in the 1980s . The Rhein - Herne canal ship was designed specifically for this canal ; normally of about 1300 -- 1350 ton capacity , it has a
maximum draft of 2.50 metres ( 8.2 ft ) , a length of approximately 80 metres ( 260 ft ) , and maximum beam of 9.50 metres ( 31.2 ft ) . Originally the Rhine -
Herne canal ended in Herne , where it met a branch of the Dortmund - Ems - Kanal running from Henrichenburg to Herne , the intersection situated just above the
East Herne lock . After the closure of the last part of the Henrichenburg to Herne canal , the Henrichenburg - Herne section of the Dortmund - Ems was added to
the Rhein - Herne Canal .
</item 2>

<item 3>
Rhine–Herne Canal
As well as this , water from the Lippe river to the east is brought in through the Datteln - Hamm Canal . Locks ( edit ) This section needs expansion . You can
help by adding to it . ( December 2009 ) Duisburg - Meiderich sluicegate ( edit ) In 1980 the current sluicegate was completed , including a 24 - metre - high (
79 ft ) under-gate and control platform , which has now become a visible yellow landmark in the Ruhr landscape . The intended harbour of the old lock is today
underwater and part of the foundations of the canal walls . This harbour was meant to be a possible spot for the eventual significant reconstruction of the lock
, but it was never used for this purpose . A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening .
</item 3>

<item 4>
Rhine–Herne Canal
In recent decades , the port was abandoned . However through the actions of the company ' United Mills ' grain shipments were made using a mobile crane . Since
late 2007 , the port has expanded and a grain loading plant installed : new mills and silos have been installed . Port of the Frederick the Great mine ( edit )
The Hafen der Zeche Friedrich der Große ( Frederick the Great mine port ) is directly south of the Port of the King Ludwig mine , as of 2009 the port is the
site of an industrial estate named the Industriegebeit Friedrich der Große . The harbour which is cut parallel to the canal is still extant , but without fixed
infrastructure , cranes etc . Port of the King Ludwig mine ( edit ) The Hafen der Zeche König Ludwig served the coal transported from , and deliveries to the
former King Ludwig mine . It is located at kilometer 38 of the canal , just upstream of the Herne Ost lock , on the north bank opposite the Hafen der Zeche
Friedrich der Große ( Frederick the Great mine port ) .
</item 4>

<item 5>
Rhine–Herne Canal
Rhine -- Herne canal - wikipedia Rhine -- Herne canal Jump to : navigation , search View from the Gasometer Oberhausen The Rhine -- Herne Canal ( German : Rhein
- Herne - Kanal ) is a 45.6 - kilometre - long ( 28.3 mi ) transportation canal in the Ruhr area of North Rhine - Westphalia , Germany , with five canal locks .
</item 5>

<item 6>
Rhine–Herne Canal
The canal was built over a period of eight years ( 5 April 1906 - 14 July 1914 ) and connects the harbour in Duisburg on the Rhine ( 51 ° 26 ′ 59 '' N 6 ° 46 ′
1 '' E ﻿ / ﻿ 51.44972 ° N 6.76694 ° E ﻿ / 51.44972 ; 6.76694 ) with the Dortmund - Ems Canal near Henrichenburg ( 51 ° 37 ′ 1 '' N 7 ° 19 ′ 19 '' E ﻿ / ﻿
51.61694 ° N 7.32194 ° E ﻿ / 51.61694 ; 7.32194 ) , following the valley of the Emscher . It was widened in the 1980s .
</item 6>

<item 7>
Rhine–Herne Canal
A possible reconstruction of the sluice gate was commissioned in 1914 with the canal opening . Instead of the old sluice of 165 metres ( 541 ft ) in length and
10 metres ( 33 ft ) in breadth a new sluice chamber with a usable length of 190 metres ( 620 ft ) and a breadth of 12 metres ( 39 ft ) were commissioned , so
that bigger ships with lighters ( barges ) as specified in Euro class II can pass through the sluice gates . Ports ( edit ) Duisburg ( edit ) Main article :
Duisburg § Duisburg Port The canal begins in Duisburg along with the Schifffahrtskanal ; connected to land by three bays of the Kanalhafen , and to the rest of
the world via the Rhine . The Rhine - Herne Canal headquarters is in the Meiderich district of Duisburg , it serves as the water and shipping management canal
and its locks from Essen to Herne . From here maintenance and repair work are organised and performed .
</item 7>

<item 8>
Rhine–Herne Canal
It was named after the nearby Castle Grimberg , of which today only the foundations remain . Built in 1914 by the Gelsenkirchener Bergwerks AG ( GBAG ) to
provide a link to the GBAG mines of Rheinelbe , Alma and Pluto as well as supplying the ironworks of ' Schalker group ' with imported ore . Around the same time
, and up to 1929 the industrial railway of Erzbahn was built , serving the Schalker and Bochum group iron and steelworks . Between 1937 and 1968 Grimberg
harbour was one of the major ports on the canal . In 1968 steel production at the southern end of the Erzbahn at Bochum ended , in 1982 the Schalker works
closed - with this the use of the port for transport of iron ore ended . Such was the emphasis on iron ore that much of the port now stands empty , part of it
nowadays is used for the processing of recycled materials for the building industry , as well as a storage facility .
</item 8>

<item 9>
Rhine–Herne Canal
Ports Wanne west and Wanne east ( edit ) See also : Wanne - Herner Eisenbahn und Hafen Like many other the port of Westhafen Wanne ( Wanne west harbour ) was
originally built for the mutual benefit of the mines and canal , with a railway connecting the two . Today the quayside still has coal traffic and associated
industries . The docks of the port at Wanner West were filled in to make room for the Güterverkehrszentrum Emscher - a logistics ( road , rail and river )
centre working in association with other companies . The Wanne - Herner Eisenbahn und Hafen GmbH ( WHE ) operates both the remaining canal side docks and the
associated railway . The Osthafen Wanne ( Port Wanne east ) are also operated by the WHE ; the ports and rail link serves a major scrap metal works . City port
of Recklinghausen ( edit ) Recklinghausen port ( 2008 ) grain terminal Originally the city of Recklinghausen had no access to the canal ; through an exchange of
land with the city of Herne the city gained access to the canal .
</item 9>

<item 10>
Rhine–Herne Canal
The main product dealt with here is pitch obtained from coal tar from the refining of coal . The port has a Pneumatic barrier . Port Luck ( edit ) Port Luck
Port Luck ( Hafen Luck ) belongs to the construction and building materials company Luck located on the east bank , a little more than 2 kilometres upstream of
Rütgers Chemicals . Port Marmorit ( edit ) Port marmorit with its single fixed crane Port Marmorit ( Hafen Marmorit ) is the port of cement and lime mortar
manufacturer and distributor Marmorit Knauf GmbH located north of a disused canal side channel and just north of the bridge carrying Wartburgstraße (
Wartburgstreet ) . The actual facility consists of little more than a pier . Waltrop lock park ( edit ) Here after 45.6 kilometres ( 28.3 mi ) ends ( or begins
) the Rhine -- Herne Canal , which meets the Dortmund - Ems canal ( at the 14.7 - kilometre mark ) near the old Henrichenburg boat lift ( replaced in 1962 by a
newer lock , and in 1989 by a new larger lock ) .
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
The former mine railway , which starts at the harbour is now a walking and biking trail . Port Victor ( edit ) Looking east - northeast towards Port Victor on
the Rhine - Herne Canal The Victor Harbor ( Hafen Victor ) was created to serve the former colliery ' Victor ' which finished all operations in 1973 . The port
is in the city of Castrop - Rauxel in the vicinity of Schloss Bladenhorst ( Castle ' Blade Horst ' ) , about 2 kilometres ( 1.2 mi ) upstream from the Hafen der
Zeche Friedrich der Große also on the south bank . Today the port still handles coal with the help of two gantry cranes . Port Rütgers ( edit ) Looking east
towards Port Rütgers Port Rütgers ( Hafen Rütgers ) is the port of Rütgers Chemicals ( founded by Julius Rütgers ) and is about 500 metres ( 1,600 ft ) upstream
of the Port Victor on the east side of the canal after the canal makes a slight bend to the north . The main product dealt with here is pitch obtained from coal
tar from the refining of coal .
</item 12>

<item 13>
Rhine–Herne Canal
The port consists of a doubled sided canal side quay together with a harbour port at right angles onto the canal , which together form a water area of 63,000
square metres ( 680,000 sq ft ) with associated dock - land of 300,000 square metres ( 3,200,000 sq ft ) The dock handles bulk goods such as solid mineral fuels
, petroleum and chemical products , stone , earth and iron and steel as well as recyclable materials , and is an important transhipment point . City port of
Gelsenkirchen ( edit ) The port of Gelsenkirchen The port of the city of Gelsenkirchen ( Stadthafen Gelsenkirchen ) was opened in July 1914 and is the oldest
port on the Rhine -- Herne Canal . The port has two docks branched from the canal situated just east of the lock at Gelsenkirchen and has a water surface of
117,800 square metres ( 1,268,000 sq ft ) .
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
Contents ( hide ) 1 Water system 2 Locks 2.1 Duisburg - Meiderich sluicegate 3 Ports 3.1 Duisburg 3.2 Oberhausen marina 3.3 City port of Essen 3.4 City port of
Gelsenkirchen 3.5 Port Grimberg 3.6 Ports Wanne west and Wanne east 3.7 City port of Recklinghausen 3.8 Port of the Frederick the Great mine 3.9 Port of the
King Ludwig mine 3.10 Port Victor 3.11 Port Rütgers 3.12 Port Luck 3.13 Port Marmorit 3.14 Waltrop lock park 4 Ecosystem 5 Cities 6 References and notes Water
system ( edit ) The distribution of water in the canal is realised through five pump stations . Located at Duisburg - Meiderich , Oberhausen , Gelsenkirchen ,
Wanne - Eickel and East Herne , they pump water from the Rhine into the canal at each stage .
</item 15>

<item 16>
Rhine–Herne Canal
at 13 : 49 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the
Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
The 45.6-km Rhine–Herne Canal in Germany’s Ruhr region links Duisburg’s Rhine harbor with the Dortmund–Ems Canal near Henrichenburg, following the Emscher
valley. Built from 1906 to 1914, widened in the 1980s, and served by five locks, it uses pumping stations to raise Rhine water and also receives water from the
Lippe via the Datteln–Hamm Canal. Designed for commercial shipping
</item 17>

<item 18>
Rhine–Herne Canal
Jump up ^ Stadthafen Essen route-industriekultur.de Jump up ^ Hafen Gelsenkirchen hafen-ge.de Jump up ^ Stadthafen Gelsenkirchen route-industriekultur.de Jump
up ^ Hafen Grimberg und Erzbahn route-industrielkultur.de ^ Jump up to : Westhafen Wanne is more clearly on the north bank of the canal , with Osthafen Wanne
almost directly opposite on the south bank . Both are just east of the Schleuse Wanne - Eickel ( Wanne - Eickel lock ) Jump up ^ In German the port is named
Stadthafen Recklinghausen ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost
multimap.com ^ Jump up to : Aerial image of Hafen der Zeche König Ludwig , ' Hafen der Zeche Friedrich der Große and Schleuse Herne - Ost maps.google.co.uk Jump
up ^ Hafen Victor route-industriekultur.
</item 18>

<item 19>
Rhine–Herne Canal
From here maintenance and repair work are organised and performed . Oberhausen marina ( edit ) The Oberhausen marina is a yacht port opened in 2004 in close
proximity to the CentrO shopping centre . The port has a water depth of 2.5 metres ( 8.2 ft ) and over 13 bridges . Also at the Oberhausen marina are the
attractions Sealife Oberhausen and Oberhausen Modellbahn World . City port of Essen ( edit ) The Stadthafen Essen ( City port of Essen ) is the youngest port on
the Rhine -- Herne Canal opened in 1934 by the city of Essen , and operated since 1987 by Stadtwerke Essen .
</item 19>

<item 20>
Rhine–Herne Canal
The terminal is used as a mooring for pleasure craft . It forms part of the Waltrop lock park . Ecosystem ( edit ) Fish that inhabit the canal include European
eel , European carp , zander , carp bream , common roach and common rudd , as well as the less common pike and rainbow trout . Cities ( edit ) Duisburg
Oberhausen Essen Bottrop Gelsenkirchen Herne Recklinghausen Castrop - Rauxel Waltrop Datteln Wikimedia Commons has media related to Rhein - Herne - Kanal .
References and notes ( edit ) Jump up ^ Route A42 of the Federal Motorways now partly follows the route of the disused canal , ie . the section from the port at
the Friedrich der Große coal mine to Bahnhofstraße in Herne .
</item 20>
=== END ITEM id=f3b1a57f31085483 ===

=== ITEM id=329b1cf615a5dc56 ===
Gold sentences and facts:
Sentence 0: Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow Never Dies ( 1997 ) .
  Fact 0.0: Geoffrey Dyson Palmer, OBE, was born on 4 June 1927.
  Fact 0.1: Geoffrey Dyson Palmer holds the OBE honour.
  Fact 0.2: Geoffrey Dyson Palmer is an English actor.
  Fact 0.3: Geoffrey Dyson Palmer is known for his roles in British television sitcoms.
  Fact 0.4: Geoffrey Dyson Palmer played Jimmy Anderson in The Fall and Rise of Reginald Perrin, which aired from 1976 to 1979.
  Fact 0.5: Geoffrey Dyson Palmer played Ben Parkinson in Butterflies, which aired from 1978 to 1983.
  Fact 0.6: Geoffrey Dyson Palmer played Lionel Hardcastle in As Time Goes By, which aired from 1992 to 2005.
  Fact 0.7: Geoffrey Dyson Palmer's film appearances include A Fish Called Wanda (1988).
  Fact 0.8: Geoffrey Dyson Palmer's film appearances include The Madness of King George (1994).
  Fact 0.9: Geoffrey Dyson Palmer's film appearances include Mrs. Brown (1997).
  Fact 0.10: Geoffrey Dyson Palmer's film appearances include Tomorrow Never Dies (1997).

Retrieved items:
<item 1>
Geoffrey Palmer (actor)
as Field Marshal Douglas Haig Inspector Morse : `` The Infernal Serpent '' ( 1990 ) as Matthew Copley - Barnes Bergerac ( 1990 ) `` Roots of Evil '' as Nigel
Carter As Time Goes By ( 1992 -- 2005 ) as Lionel Hardcastle The Legacy of Reginald Perrin ( 1996 ) as Jimmy Anderson Alice Through the Looking Glass ( 1998 )
as White King The Savages ( 2001 ) as Donald The 1940s House ( 2001 ) as Narrator Absolute Power ( 2003 ) as Lord Harcourt Grumpy Old Men ( 2003 -- 2004 , 2006
) as Narrator He Knew He Was Right ( 2004 ) as Sir Marmaduke Rowley Grumpy Old Holidays ( 2006 ) as Narrator Ashes to Ashes : `` Episode 8 '' ( 2008 ) ; as Lord
Scarman The Long Walk to Finchley ( 2008 ) ;
</item 1>

<item 2>
Robbie Coltrane
Conway `` A Matter of Principle '' 1982 Sin on Saturday 1982 Five Go Mad in Dorset Female shopkeeper / Male gypsy Season 1 , Episode 1 of The Comic Strip
Presents Are You Being Served Dynamite - truck driver on CB Radio `` Calling All Customers '' Alfresco various 1984 The Young Ones Doctor in Episode `` Bambi ''
, Bouncer in Episode `` Oil '' Blackadder the Third Samuel Johnson `` Ink and Incapability '' Tutti Frutti Danny McGlone Nominated -- British Academy Television
Award for Best Actor 1988 Blackadder 's Christmas Carol The Spirit of Christmas 1989 The Robbie Coltrane Special LWT comedy Special 1990 Danny Champion of the
World Victor Hazell 1991 Screen One Psychiatrist Liam Kane `` Alive And Kicking '' 1993 The Legend of Lochnagar The old man TV film , voice 1993 -- 1995 2006
Cracker Dr.
</item 2>

<item 3>
Geoffrey Palmer (actor)
Two sitcom roles brought him attention in the 1970s : the hapless brother - in - law of Reggie Perrin in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) ,
and the phlegmatic Ben Parkinson in Carla Lane 's Butterflies ( 1978 -- 83 ) . He has continued to appear in productions written by Perrin creator David Nobbs ,
the latest being the radio comedy The Maltby Collection . He starred opposite Judi Dench for over a decade in the BBC situation comedy As Time Goes By ( 1992 --
2005 ) . During this time he also appeared with Dench in other productions , including the James Bond film Tomorrow Never Dies , in which he portrayed Admiral
Roebuck , and Mrs. Brown , playing Sir Henry Ponsonby to Dench 's Queen Victoria . He played Doctor Price in the Fawlty Towers episode `` The Kipper and the
Corpse '' , determined to get breakfast amidst the confusion caused by the death of a guest and Basil 's inept way of handling the emergency .
</item 3>

<item 4>
Robbie Coltrane
South Atlantic Raiders GLC : The Carnage Continues ... The Pope Must Die Detectives on the Edge of a Nervous Breakdown Churchill : The Hollywood Years The Hunt
for Tony Blair Related articles Bad News Bad News ( album ) Bootleg 20th Century Coyote French and Saunders BAFTA TV Award for Best Actor Paul Rogers ( 1955 )
Peter Cushing ( 1956 ) Michael Gough ( 1957 ) Michael Hordern ( 1958 ) Donald Pleasence ( 1959 ) Patrick McGoohan ( 1960 ) Lee Montague ( 1961 ) Rupert Davies (
1962 ) Harry H. Corbett ( 1963 ) Alan Badel ( 1964 ) Patrick Wymark ( 1965 ) Alan Badel ( 1966 ) Warren Mitchell ( 1967 ) Eric Porter ( 1968 ) Roy Dotrice (
1969 ) Edward Woodward ( 1970 ) Keith Michell ( 1971 ) John Le Mesurier ( 1972 ) Anthony Hopkins ( 1973 ) Frank Finlay ( 1974 ) Peter Barkworth ( 1975 ) John
Hurt ( 1976 ) Derek Jacobi (
</item 4>

<item 5>
Robbie Coltrane
) Bill Nighy ( 2004 ) Rhys Ifans ( 2005 ) Mark Rylance ( 2006 ) Jim Broadbent ( 2007 ) Andrew Garfield ( 2008 ) Stephen Dillane ( 2009 ) Kenneth Branagh ( 2010
) Daniel Rigby ( 2011 ) Dominic West ( 2012 ) Ben Whishaw ( 2013 ) Sean Harris ( 2014 ) Jason Watkins ( 2015 ) Mark Rylance ( 2016 ) Adeel Akhtar ( 2017 ) VIAF
: 107686124 LCCN : no95038681 ISNI : 0000 0001 1002 5330 GND : 140684794 SUDOC : 110194942 BNF : cb14031105k ( data ) SNAC : w6320rb1 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Robbie_Coltrane&oldid=822199192 '' Categories : 21st - century Scottish male actors 1950 births Living people Alumni
of the University of Edinburgh BAFTA winners ( people ) Alumni of the Glasgow School of Art The
</item 5>

<item 6>
Robbie Coltrane
Sgt . Troy 1985 Defence of the Realm Leo McAskey 1986 Caravaggio Scipione 1986 Mona Lisa Thomas Eat the Rich Jeremy 1988 Fruit Machine , The The Fruit Machine
Annabelle 1989 Henry V Falstaff 1989 Bert Rigby , You 're a Fool Sid Trample 1989 Let It Ride Ticket Seller 1989 Danny , the Champion of the World Victor Hazell
1989 Slipstream Montclaire 1990 Midnight Breaks Fat 1990 Nuns on the Run Charlie McManus / Sister Inviolata 1990 Perfectly Normal Alonzo Turner 1991 Pope Must
Die , The The Pope Must Die The Pope 1991 Triple Bogey on a Par Five Hole Steffano Baccardi Oh , What a Night Todd Nominated -- Genie Award for Best Performance
by an Actor in a Supporting Role 1993 Boswell & Johnson 's Tour of the Western Isles Dr. Samuel Johnson 1993 Adventures of Huck Finn , The The Adventures of
Huck Finn Duke 1995 GoldenEye Valentin Dmitrovich Zukovsky 1997 Buddy Dr.
</item 6>

<item 7>
Robbie Coltrane
Jaggers 2014 Effie Doctor Television ( edit ) Year Title Role Notes 1979 Play for Today Jimmie `` Waterloo Sunset '' 1980 The Lost Tribe Border Post Guard ``
Keep Us Alive '' 1981 Metal Mickey Jason `` Mickey the Demon Barber '' 1981 -- 1984 A Kick Up the Eighties All ten episodes 1981 Keep It in the Family Mr.
</item 7>

<item 8>
Robbie Coltrane
He played the part of Falstaff in Kenneth Branagh 's Henry V ( 1989 ) He co-starred with Eric Idle in Nuns on the Run ( 1990 ) , and played the Pope in The Pope
Must Die ( 1991 ) . He also played a would - be private detective obsessed with Humphrey Bogart in the TV play The Bogie Man . His roles continued in the 1990s
with the TV series Cracker ( 1993 -- 1996 , returning in 2006 for a one - off special ) , in which he starred as forensic psychologist Dr. Edward `` Fitz ''
Fitzgerald . The role won him three BAFTA awards . Roles in bigger films followed ; the James Bond films GoldenEye ( 1995 ) and The World Is Not Enough ( 1999 )
, a supporting role in From Hell ( 2001 ) , as well as half - giant Rubeus Hagrid in the Harry Potter films ( 2001 -- 2011 ) . J.K.
</item 8>

<item 9>
Geoffrey Palmer (actor)
Geoffrey Palmer ( actor ) - wikipedia Geoffrey Palmer ( actor ) Jump to : navigation , search Geoffrey Palmer OBE Palmer performing at A Breath of Fresh Air ,
June 2008 ( 1927 - 06 - 04 ) 4 June 1927 ( age 90 ) London , England Occupation Actor Years active 1958 -- present Spouse ( s ) Sally Green ( m . 1963 )
Children 2 , including Charles Palmer Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms
playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time
Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow
Never Dies ( 1997 ) .
</item 9>

<item 10>
Geoffrey Palmer (actor)
Terence `` A Surfeit of H2O '' ( 1965 ) as Martin Smythe The Saint : `` The Rough Diamonds '' ( 1963 ) as Pete Ferguson Gideon 's Way ( TV Series ) `` The Alibi
Man '' ( 1965 ) as Jeff Grant The Baron : `` Masquerade '' ( 1966 ) as Anstruther `` The Killing '' ( 1966 ) as Anstuther The Wednesday Play : Cathy Come Home (
1966 ) as Property Agent Mrs Thursday ( 1966 ) as Henry Baxter Doctor Who : Doctor Who and the Silurians ( 1970 ) as Masters The Mutants ( 1972 ) as
Administrator `` Voyage of the Damned '' ( 2007 ) as Captain Hardaker Colditz ( 1972 ) as Doc The Fall and Rise of Reginald Perrin ( 1976 -- 1979 ) as Jimmy
Anderson Butterflies ( 1978 -- 1983 ) as Ben Parkinson The Professionals ( 1978 ) as Sinclair in `` Where The Jungle Ends '' Fawlty Towers : `` The Kipper and
the Corpse '' ( 1979 ) as Dr.
</item 10>
=== END ITEM id=329b1cf615a5dc56 ===

=== ITEM id=24bc2a642fbcdad3 ===
Gold sentences and facts:
Sentence 0: Other applications are short - circuit - proof extra-low voltage transformers for toys or doorbell installations .
  Fact 0.0: Other applications are short-circuit-proof extra-low voltage transformers for toys.
  Fact 0.1: Other applications are short-circuit-proof extra-low voltage transformers for doorbell installations.

Retrieved items:
<item 1>
Transformer types
The epoxy protects the windings from dust and corrosive atmospheres . However , because the molds for casting the coils are only available in fixed sizes , the
design of the transformers is less flexible , which may make them more costly if customized features ( voltage , turns ratio , taps ) are required . Isolating
transformer ( edit ) An isolation transformer links two circuits magnetically , but provides no metallic conductive path between the circuits . An example
application would be in the power supply for medical equipment , when it is necessary to prevent any leakage from the AC power system into devices connected to
a patient . Special purpose isolation transformers may include shielding to prevent coupling of electromagnetic noise between circuits , or may have reinforced
insulation to withstand thousands of volts of potential difference between primary and secondary circuits . Instrument transformer ( edit ) Main article :
Instrument transformer Instrument transformers Instrument transformers are typically used to operate instruments from high voltage lines or high current
circuits , safely isolating measurement and control circuitry from the high voltages or currents . The primary winding of the transformer is connected to the
high voltage or high current circuit , and the meter or relay is connected to the secondary circuit .
</item 1>

<item 2>
Transformer types
Audio transformers are those specifically designed for use in audio circuits to carry audio signal . They can be used to block radio frequency interference or
the DC component of an audio signal , to split or combine audio signals , or to provide impedance matching between high impedance and low impedance circuits ,
such as between a high impedance tube ( valve ) amplifier output and a low impedance loudspeaker , or between a high impedance instrument output and the low
impedance input of a mixing console . Audio transformers that operate with loudspeaker voltages and current are larger than those that operate at microphone or
line level , which carry much less power . Bridge transformers connect 2 - wire and 4 - wire communication circuits . Being magnetic devices , audio
transformers are susceptible to external magnetic fields such as those generated by AC current - carrying conductors . `` Hum '' is a term commonly used to
describe unwanted signals originating from the `` mains '' power supply ( typically 50 or 60 Hz ) . Audio transformers used for low - level signals , such as
those from microphones , often include magnetic shielding to protect against extraneous magnetically coupled signals .
</item 2>

<item 3>
Transformer types
1 Uses 1.11 Resonant transformer 1.11. 1 Constant voltage transformer 1.12 Ferrite core 1.12.
</item 3>

<item 4>
Transformer types
Loudspeaker transformer ( edit ) Loudspeaker transformer in old radio In the same way that transformers create high voltage power transmission circuits that
minimize transmission losses , loudspeaker transformers can power many individual loudspeakers from a single audio circuit operated at higher than normal
loudspeaker voltages . This application is common in public address applications . Such circuits are commonly referred to as constant - voltage speaker systems
. Such systems are also known by the nominal voltage of the loudspeaker line , such as 25 - , 70 - and 100 - volt speaker systems ( the voltage corresponding to
the power rating of a speaker or amplifier ) . A transformer steps up the output of the system 's amplifer to the distribution voltage . At the distant
loudspeaker locations , a step - down transformer matches the speaker to the rated voltage of the line , so the speaker produces rated nominal output when the
line is at nominal voltage . Loudspeaker transformers commonly have multiple primary taps to adjust the volume at each speaker in steps .
</item 4>

<item 5>
Transformer types
Measurement of high voltages is possible by the potential transformers . Combined instrument transformer ( edit ) Combined instrument transformer A combined
instrument transformer encloses a current transformer and a voltage transformer in the same transformer . There are two main combined current and voltage
transformer designs : oil - paper insulated and SF insulated . One advantage of applying this solution is reduced substation footprint , due to reduced number
of transformers in a bay , supporting structures and connections as well as lower costs for civil works , transportation and installation . Pulse transformer (
edit ) Bothhand TS6121A pulse transformer A pulse transformer is a transformer that is optimised for transmitting rectangular electrical pulses ( that is ,
pulses with fast rise and fall times and a relatively constant amplitude ) . Small versions called signal types are used in digital logic and telecommunications
circuits , often for matching logic drivers to transmission lines . Medium - sized power versions are used in power - control circuits such as camera flash
controllers . Larger power versions are used in the electrical power distribution industry to interface low - voltage control circuitry to the high - voltage
gates of power semiconductors .
</item 5>

<item 6>
Transformer types
Applications : Intermediate frequency ( IF ) transformer in superheterodyne radio receiver Tank transformers in radio transmitters Tesla coil CCFL inverter
Oudin coil ( or Oudin resonator ; named after its inventor Paul Oudin ) D'Arsonval apparatus Ignition coil or induction coil used in the ignition system of a
petrol engine Electrical breakdown and insulation testing of high voltage equipment and cables . In the latter case , the transformer 's secondary is resonated
with the cable 's capacitance . Constant voltage transformer ( edit ) See also : Voltage regulator § Constant - voltage transformer By arranging particular
magnetic properties of a transformer core , and installing a ferro - resonant tank circuit ( a capacitor and an additional winding ) , a transformer can be
arranged to automatically keep the secondary winding voltage relatively constant for varying primary supply without additional circuitry or manual adjustment .
Ferro - resonant transformers run hotter than standard power transformers , because regulating action depends on core saturation , which reduces efficiency .
The output waveform is heavily distorted unless careful measures are taken to prevent this . Saturating transformers provide a simple rugged method to stabilize
an AC power supply .
</item 6>

<item 7>
Transformer types
It acts then both as a voltage transformer and as a magnetic ballast . Other applications are short - circuit - proof extra-low voltage transformers for toys or
doorbell installations . Resonant transformer ( edit ) Further information : Resonant inductive coupling Further information : Tesla coil § Resonant transformer
A resonant transformer is a transformer in which one or both windings has a capacitor across it and functions as a tuned circuit . Used at radio frequencies ,
resonant transformers can function as high Q factor bandpass filters . The transformer windings have either air or ferrite cores and the bandwidth can be
adjusted by varying the coupling ( mutual inductance ) . One common form is the IF ( intermediate frequency ) transformer , used in superheterodyne radio
receivers . They are also used in radio transmitters . Resonant transformers are also used in electronic ballasts for gas discharge lamps , and high voltage
power supplies . They are also used in some types of switching power supplies . Here the short - circuit inductance value is an important parameter that
determines the resonance frequency of the resonant transformer .
</item 7>

<item 8>
Transformer types
Audio transformers were originally designed to connect different telephone systems to one another while keeping their respective power supplies isolated , and
are still commonly used to interconnect professional audio systems or system components , to eliminate buzz and hum . Such transformers typically have a 1 : 1
ratio between the primary and the secondary . These can also be used for splitting signals , balancing unbalanced signals , or feeding a balanced signal to
unbalanced equipment . Transformers are also used in DI boxes to convert high - impedance instrument signals ( e.g. , bass guitar ) to low impedance signals to
enable them to connect to a microphone input on the mixing console . A particularly critical component is the output transformer of a valve amplifier . Valve
circuits for quality reproduction have long been produced with no other ( inter-stage ) audio transformers , but an output transformer is needed to couple the
relatively high impedance ( up to a few hundred ohms depending upon configuration ) of the output valve ( s ) to the low impedance of a loudspeaker . ( The
valves can deliver a low current at a high voltage ; the speakers require high current at low voltage . ) Most solid - state power amplifiers need no output
transformer at all .
</item 8>

<item 9>
Transformer types
1 Constant voltage transformer 1.12 Ferrite core 1.12. 1 Planar transformer 1.13 Oil cooled transformer 1.14 Cast resin transformer 1.15 Isolating transformer 2
Instrument transformer 2.1 Current transformer 2.2 Voltage transformer or potential transformer 2.3 Combined instrument transformer 3 Pulse transformer 4 RF
transformer 4.1 Air - core transformer 4.2 Ferrite - core transformer 4.3 Transmission - line transformer 4.4 Balun 5 IF transformer 6 Audio transformer 6.1
Loudspeaker transformer 6.2 Output transformer 6.3 Small signal transformer 6.4 Interstage and coupling transformers 7 Other types 7.1 Transactor 7.2 Hedgehog
7.3 Variometer and variocoupler 7.4 Rotary transformer 7.5 Variable differential transformer 7.6 Resolver and synchro 8 See also 9 References Power transformers
( edit ) Laminated core ( edit ) Laminated core transformer This is the most common type of transformer , widely used in electric power transmission and
appliances to convert mains voltage to low voltage to power electronic devices .
</item 9>

<item 10>
Transformer types
This is a common method used in portable current measuring instruments but permanent installations use more economical types of current transformer . Voltage
transformer or potential transformer ( edit ) Voltage transformers ( VT ) , also called potential transformers ( PT ) , are a parallel connected type of
instrument transformer , used for metering and protection in high - voltage circuits or phasor phase shift isolation . They are designed to present negligible
load to the supply being measured and to have an accurate voltage ratio to enable accurate metering . A potential transformer may have several secondary
windings on the same core as a primary winding , for use in different metering or protection circuits . The primary may be connected phase to ground or phase to
phase . The secondary is usually grounded on one terminal . There are three primary types of voltage transformers ( VT ) : electromagnetic , capacitor , and
optical . The electromagnetic voltage transformer is a wire - wound transformer . The capacitor voltage transformer uses a capacitance potential divider and is
used at higher voltages due to a lower cost than an electromagnetic VT . An optical voltage transformer exploits the electrical properties of optical materials
. Measurement of high voltages is possible by the potential transformers .
</item 10>
=== END ITEM id=24bc2a642fbcdad3 ===

=== ITEM id=684b07e97702457e ===
Gold sentences and facts:
Sentence 0: Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate, representing the 13th District since 1996.
  Fact 0.0: Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate.
  Fact 0.1: Suzanne N.J. 'Susie' Chun Oakland represents the 13th District.
  Fact 0.2: Suzanne N.J. 'Susie' Chun Oakland has represented the 13th District since 1996.
Sentence 1:  Previously she was a member of the Hawaii House of Representatives from 1990-96.
  Fact 1.0: Suzanne N.J. 'Susie' Chun Oakland was previously a member of the Hawaii House of Representatives.
  Fact 1.1: Suzanne N.J. 'Susie' Chun Oakland was a member of the Hawaii House of Representatives from 1990 to 1996.
Sentence 2:  The lower chamber of the legislature is the Hawaiʻi House of Representatives.
  Fact 2.0: The lower chamber of the Hawaii legislature is the Hawaiʻi House of Representatives.

Retrieved items:
<item 1>
The entries profile figures in business, politics, military service, science, philanthropy, and the arts. Hawaiian courtiers Charles Hastings Judd and George
Macfarlane accompanied King Kalākaua on his 1881 world tour. Other notable subjects include eugenics advocate Wickliffe Draper; enslaved-born abolitionist Moses
Grandy; inventor Ross Winans; Maine’s first governor William King; Western Canadian investor Augustus Nanton; missionary Wilfred Grenfell; Springfield founder
William P
</item 1>

<item 2>
The material surveys legislatures, institutions, and historical sites. The West Indies Federation’s territories became nine independent states and four British
territories; Guyana and Belize were observers. Hawaii, Alaska, Maryland, and Quebec have bicameral or historically bicameral legislatures; Alaska’s is the
smallest bicameral U.S. legislature. Oregon’s territorial legislature preceded statehood. Hawaii’s Capitol houses state government. Quebec’s legislature became
unicameral in 1968; Majorca’s Gran i General
</item 2>

<item 3>
Hawaii Senate
The Hawaiʻi State Senate is the upper chamber of the Hawaii State Legislature.

 The senate consists of twenty-five members elected from an equal number of constituent districts across the islands.

 The senate is led by the President of the Senate, elected from the membership of the body, currently Ron Kouchi.

 The forerunner of the Hawaii State Senate during the government of the Kingdom of Hawaiʻ i was the House of Nobles originated in 1840.

 In 1894 the Constitution of the Republic of Hawaii renamed the upper house the present senate.

 Senators are elected to four-year terms and are not subject to term limits.

 Like most state legislatures in the United States, the Hawaii State Senate is a part-time body and senators often have active careers outside government.

 The lower chamber of the legislature is the Hawaiʻi House of Representatives.

 The membership of the Senate also elects additional officers to include the Senate Vice President, Senate Chief Clerk, Assistant Chief Clerk, Senate Sergeant
at Arms and Assistant Sergeant at Arms.
</item 3>

<item 4>
Oregon Territorial Legislature
Oregon’s Territorial Legislature was a bicameral legislative body created by the United States Congress in 1848 as the legislative branch of the government of
the Oregon Territory.

 The upper chamber Council and lower chamber House of Representatives first met in July 1849; they served as the region's legislative body until Oregon became a
state in February 1859, when they were replaced by the bicameral Oregon State Legislature.
</item 4>

<item 5>
Suzanne Chun Oakland: liberal Hawaii senator since 1996; state representative, 1990–96. John Márquez: first Latino Richmond councilman; served 18 years,
including vice mayor. Suresh Haware: BJP politician, former nuclear scientist and affordable-housing developer. Hajime Hirota: Japanese national legislator,
2004–16. Frank Jackson: Alabama legislator and Opp civic leader. Paul Clyne: Albany DA, 2001–04
</item 5>

<item 6>
Suzanne Chun Oakland
Suzanne N.J. 'Susie' Chun Oakland is a Democratic member of the Hawaii Senate, representing the 13th District since 1996.

 Previously she was a member of the Hawaii House of Representatives from 1990-96.

 She is generally considered to have liberal political views.
</item 6>

<item 7>
Ophelia Ford
Ophelia Ford (born July 5, 1950) was a member of the Tennessee Senate.

 She is the younger sister of former state senator John Ford and former Congressman Harold Ford, Sr., and the aunt of former Congressman Harold Ford, Jr. She
represented Senate District 29, which covers South Memphis and North Memphis.
</item 7>

<item 8>
Lillian Hellman
Lillian Florence Hellman (June 20, 1905 – June 30, 1984) was an American dramatist and screenwriter known for her success as a playwright on Broadway, as well
as her left-wing sympathies and political activism.

 She was blacklisted after her appearance before the House Committee on Un-American Activities (HUAC) at the height of the anti-communist campaigns of 1947–52.

 Although she continued to work on Broadway in the 1950s, her blacklisting by the American film industry caused a drop in her income.

 Many praised Hellman for refusing to answer questions by HUAC, but others believed, despite her denial, that she had belonged to the Communist Party.
</item 8>

<item 9>
Hawaii State Legislature
The Hawaii State Legislature is the state legislature of the U.S. state of Hawaii.

 The state legislature is a bicameral body consisting of a lower house, the Hawaii State House of Representatives, with 51 representatives, and an upper house,
the 25-member Hawaii State Senate.

 There are a total of 76 representatives in the legislature, each representing single member districts across the islands.

 The powers of the legislature are granted under Article III of the Constitution of Hawaii.
</item 9>

<item 10>
Hajime Hirota
Hajime Hirota (広田 一 , Hirota Hajime , born October 10, 1968) is a Japanese politician of the Democratic Party and a former member of the House of Councillors in
the National Diet, having served two terms from 2004 until 2016.

 He previously served two terms in the Kōchi Prefectural Assembly from 1995 until 2001.
</item 10>

<item 11>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 11>

<item 12>
Susan Combs
Susan Combs (born February 26, 1945) is a Republican politician from the U.S. state of Texas, who served from 2007 to 2015 as the state's Comptroller of Public
Accounts.

 Prior to her tenure as Comptroller, Combs had served two terms as Commissioner of the Texas Department of Agriculture from 1999–2007, taking the reins as the
first woman elected to that office in 1998.

 Combs also served two terms in the Texas House of Representatives.

 On July 10, 2017, Combs was nominated by U.S. President Donald Trump to be the Assistant Secretary of the Interior for Policy, Management and Budget.
</item 12>

<item 13>
2012 Hawaii Warriors football team
The 2012 Hawaii Warriors football team represented the University of Hawaii at Manoa in the 2012 NCAA Division I FBS football season.

 They were led by first-year head coach Norm Chow and played their home games at Aloha Stadium.

 They were first year members of the Mountain West Conference.

 They finished the season 3–9, 1–7 in Mountain West play to finish in a tie for ninth place.
</item 13>

<item 14>
Maryland General Assembly
The Maryland General Assembly is the state legislature of the U.S. state of Maryland that convenes within the State House in Annapolis.

 It is a bicameral body: the upper chamber, the Maryland State Senate, has 47 representatives and the lower chamber, the Maryland House of Delegates, has 141
representatives.

 Members of both houses serve four-year terms.

 Each house elects its own officers, judges the qualifications and election of its own members, establishes rules for the conduct of its business, and may
punish or expel its own members.
</item 14>

<item 15>
Alaska Legislature
The Alaska Legislature is the state legislature of the U.S. state of Alaska.

 It is a bicameral institution, consisting of the lower Alaska House of Representatives, with 40 members, and the upper house Alaska Senate, with 20 members.

 There are 40 House Districts (1-40) and 20 Senate Districts (A-T).

 With a total of 60 lawmakers, the Alaska Legislature is the smallest bicameral state legislature in the United States and the second-smallest of all state
legislatures (only the 49-member unicameral Nebraska Legislature is smaller).

 There are no term limits for either chamber.
</item 15>

<item 16>
Pamela Gilbert: consumer-rights lawyer/lobbyist; Nuria Oliver: leading Spanish computer scientist; Aloha Dalire: first Miss Aloha Hula; Yannis Pappas: comedian,
former social worker; Li Sizhong: influential Chinese ichthyologist; Mike Long: technology-company CEO; Marjorie Scardino: first woman to lead a FTSE 100 firm;
Richard Yoo: Rackspace co-founder; Robin Chase: Zipcar co-founder;
</item 16>

<item 17>
Aloha Dalire
Fabianne Pomaialoha Wong Dalire, known professionally as Aloha Dalire, (June 22, 1950 – August 6, 2014) was an American Hawaiian kumu hula, or master hula
teacher.

 She won the first Miss Aloha Hula as Aloha Wong, in 1971, the same year that the Merrie Monarch Festival was established.

 The Miss Aloha Hula title is hula's top solo wahine (women's) honor.
</item 17>

<item 18>
Henry Sawyer was a Philadelphia lawyer, civil-rights activist, and councilman whose Supreme Court arguments shaped Establishment Clause law. Kellogg executive
A. D. David Mackay was CEO from 2006 to 2011. George McKelvey and Dannel McCollum were Ohio and Illinois mayors; McCollum also wrote about his mother’s landmark
case. William King won Maine’s first gubernatorial election unopposed in 1820. Other entries cover Kentucky’s Sanders–Brown aging center
</item 18>

<item 19>
Charles Hastings Judd
Colonel Charles Hastings Judd (September 8, 1835 – April 18, 1890) was an American businessman, rancher, courtier and politician of the Kingdom of Hawaii.

 He served as Chamberlain and Colonel of the military staff of King Kalākaua and traveled with the monarch on his 1881 world tour.
</item 19>

<item 20>
Hawaii State Capitol
The Hawaii State Capitol is the official statehouse or capitol building of the U.S. state of Hawaii.

 From its chambers, the executive and legislative branches perform the duties involved in governing the state.

 The Hawaii State Legislature—composed of the twenty-five member Hawaii State Senate led by the President of the Senate and the fifty-one member Hawaii State
House of Representatives led by the Speaker of the House—convenes in the building.

 Its principal tenants are the Governor of Hawaii and Lieutenant Governor of Hawaii, as well as all legislative offices and the Legislative Reference Bureau.
</item 20>
=== END ITEM id=684b07e97702457e ===

=== ITEM id=644efdb15ff87867 ===
Gold sentences and facts:
Sentence 0:  They competed at the 2015 Pacific Games, where they finished with an 0-4 record.
  Fact 0.0: The unnamed subject competed at the 2015 Pacific Games
  Fact 0.1: The unnamed subject finished the 2015 Pacific Games with an 0-4 record
Sentence 1: Basketball at the 2015 Pacific Games in Port Moresby, Papua New Guinea was held at the BSP Arena and PNG Power Dome on 3–12 July 2015.
  Fact 1.0: Basketball at the 2015 Pacific Games was held in Port Moresby, Papua New Guinea
  Fact 1.1: Basketball at the 2015 Pacific Games was held at the BSP Arena and PNG Power Dome
  Fact 1.2: Basketball at the 2015 Pacific Games was held on 3 to 12 July 2015

Retrieved items:
<item 1>
Graph query row:
event: 2015 Pacific Games
event_relationship: LOCATED_IN
city: Port Moresby
city_relationship: LOCATED_IN
country: Papua New Guinea
</item 1>

<item 2>
Kiribati at the 2015 Pacific Games
Kiribati competed at the 2015 Pacific Games in Port Moresby, Papua New Guinea from 4 to 18 July 2015.

 A total of 86 competitors for Kiribati were listed as of 4 July 2015.
</item 2>

<item 3>
Australia at the 2015 Pacific Games
Australia competed at the 2015 Pacific Games in Port Moresby, Papua New Guinea from 4 to 18 July 2015.

 Australia qualified 43 athletes.

 It was the first time that Australia has competed in the Pacific Games.
</item 3>

<item 4>
2015 Pan American Games
The 2015 Pan American Games, officially the XVII Pan American Games and commonly known as the Toronto 2015 Pan-Am Games (French: "Jeux panaméricains de 2015 à
Toronto" ), were a major international multi-sport event celebrated in the tradition of the Pan American Games, as governed by Pan American Sports Organization
(PASO).

 The games were held from July 10 to 26, 2015 in Toronto, Ontario, Canada; preliminary rounds in certain events began on July 7, 2015.

 These were the third Pan American games hosted by Canada, and the first in the province of Ontario.

 The Games were held at venues in Toronto and seventeen other Golden Horseshoe communities.

 The Pan American Games and 2015 Parapan American Games were organized by the Toronto Organizing Committee for the 2015 Pan and Parapan American Games (TO2015).
</item 4>

<item 5>
Basketball at the 2015 Pacific Games
Basketball at the 2015 Pacific Games in Port Moresby, Papua New Guinea was held at the BSP Arena and PNG Power Dome on 3–12 July 2015.
</item 5>

<item 6>
2015 Pacific Games
The 2015 Pacific Games was held in Port Moresby, Papua New Guinea, from 4 to 18 July 2015.

 It was the fifteenth staging of the Pacific Games.
</item 6>

<item 7>
2015 Spengler Cup
The 89th Spengler Cup was an ice hockey competition held in Davos, Switzerland between 26 and 31 December 2015.

 All matches were played at HC Davos's home known as Vaillant Arena.

 Six competing teams were split into two groups of three (in the round-robin series).

 The two groups, named Torriani and Cattini, are named after legendary Swiss hockey players Richard 'Bibi' Torriani and the Cattini brothers, Hans and
Ferdinand.
</item 7>

<item 8>
Women's football at the 2015 Pacific Games
The 2015 Pacific Games women's football tournament was the 4th edition of the Pacific Games women's football tournament.

 The women's football tournament was held in Port Moresby, Papua New Guinea between 6–16 July 2015 as part of the 2015 Pacific Games.

 The tournament was open to full women's national teams (unlike the men's tournament, which was age-restricted).
</item 8>

<item 9>
2014–15 Iona Gaels men's basketball team
The 2014–15 Iona Gaels men's basketball team represented Iona College during the 2014–15 NCAA Division I men's basketball season.

 The Gaels, led by fifth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 26–9, 17–3 in MAAC play to finish win the MAAC regular season championship.

 They defeated Siena and Monmouth to advance to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament where they
lost in the first round to Rhode Island.
</item 9>

<item 10>
Athletics at the 2002 Asian Games
Athletics was contested from October 7 to October 14 at the 2002 Asian Games in Busan Asiad Main Stadium, Busan, South Korea.

 A total of 460 athletes (comprising 281 men and 179 women) from 39 nations took part in the competition.

 Afghanistan, Bhutan, Brunei, Laos and Maldives were the only nations without a representative in the events.
</item 10>

<item 11>
2015–16 Iona Gaels men's basketball team
The 2015–16 Iona Gaels men's basketball team represented Iona College during the 2015–16 NCAA Division I men's basketball season.

 The Gaels, led by sixth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference (MAAC).

 They finished the season 22–11, 16–4 in MAAC play to finish in second place.

 They defeated Canisius, Siena, and Monmouth to be champions of the MAAC Tournament and earn the conference's automatic bid to the NCAA Tournament where, as a
#13 seed, they lost in the first round to Iowa State.
</item 11>

<item 12>
2013–14 Iona Gaels men's basketball team
The 2013–14 Iona Gaels men's basketball team represented Iona College during the 2013–14 NCAA Division I men's basketball season.

 The Gaels, led by fourth year head coach Tim Cluess, played their home games at the Hynes Athletic Center and were members of the Metro Atlantic Athletic
Conference.

 They finished the season 22–11, 17–3 to win the MAAC regular season championship.

 They advanced to the championship game of the MAAC Tournament where they lost to Manhattan.

 As a regular season conference champion who failed to win their conference tournament, they received an automatic bid to the National Invitation Tournament
where they lost in the first round to Louisiana Tech.
</item 12>

<item 13>
Men's football at the 2015 Pacific Games
The 2015 Pacific Games men's football tournament was the 14th edition of the Pacific Games men's football tournament.

 The men's football tournament was held in Port Moresby, Papua New Guinea between 3–17 July 2015 as part of the 2015 Pacific Games.

 The tournament was age-restricted and open to men's under-23 national teams only.
</item 13>

<item 14>
Equatorial Guinea at the 2016 Summer Olympics
Equatorial Guinea competed at the 2016 Summer Olympics in Rio de Janeiro, Brazil, which was held from 5 to 21 August 2016.

 The country's participation at Rio marked its ninth appearance in the Summer Olympics since its début in the 1984 Summer Olympics.

 The delegation included two track and field athletes, Benjamin Enzema and Reïna-Flor Okori who both qualified for the Games through wildcard places since their
fastest times did not meet the required qualification standards, Okori was selected as the flag bearer for the opening and closing ceremonies.

 Enzema did not advance beyond the qualification round for the men's 800 metres event and Okori was unable to start the women's 100 metre hurdles contest.
</item 14>

<item 15>
Vanuatu national under-23 football team
The Vanuatu national under-23 football team, also known as Vanuatu Cyclone, represents Vanuatu at U23 tournaments.

 The team is considered to be the feeder team for the Vanuatu national football team.

 They are controlled by the Vanuatu Football Federation.

 The team has gained notoriety for thrashing Micronesia's side 46–0 in the 2015 Pacific Games.
</item 15>

<item 16>
Kiribati national basketball team
The Kiribati national basketball team are the basketball side that represent Kiribati in international competitions.

 They competed at the 2015 Pacific Games, where they finished with an 0-4 record.
</item 16>

<item 17>
2001 Goodwill Games
The 2001 Goodwill Games was the fifth and final edition of the international multi-sport event.

 The competition was held in Brisbane, Queensland, Australia from 29 August to 9 September 2001.

 A total around 1300 athletes took part in 14 sporting competitions.
</item 17>

<item 18>
Nicolas N'Godrela
Nicolas N'Godrela (born (6 October 1984) is a New Caledonian tennis player.

 He won the Men's singles and Men's doubles gold medal at the 2015 Pacific Games.

 Apart from that, he was also part of the New Caledonian Tennis Team which won Gold at the 2015 Pacific Games Men's Team Event.
</item 18>

<item 19>
Powerlifting at the 2015 Pacific Games
Powerlifting at the 2015 Pacific Games was held from 9–10 July 2015 in the Sir John Guise Indoor Power Dome at Port Moresby, Papua New Guinea.

 The host nation Papua New Guinea was the dominant team, particularly in the women's divisions where it claimed six of the seven possible gold medals.

 Nauru was the strongest team in the men's divisions, winning four of the eight weight categories.

 Telupe Iosefa received the first ever gold medal won by Tuvalu at the Pacific Games in the 120 kg male division.
</item 19>

<item 20>
2015 Apia International Sydney – Women's Doubles
Tímea Babos and Lucie Šafářová were the defending champions, but chose not to participate together.

 Babos played alongside Kristina Mladenovic, but lost in the semifinals to Raquel Kops-Jones and Abigail Spears.

 Šafářová teamed up with Belinda Bencic, but lost in the first round to Kimiko Date-Krumm and Karolína Plíšková.

<br>
</item 20>
=== END ITEM id=644efdb15ff87867 ===
