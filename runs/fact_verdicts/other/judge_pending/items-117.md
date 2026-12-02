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

=== ITEM id=829c23d0a9dfcbae ===
Gold sentences and facts:
Sentence 0: `` Bad Boys '' is a 1987 song by the Jamaican reggae band Inner Circle , which obtained high popularity in the United States after its re-release in 1993 , peaking at number 8 on the Billboard Hot 100 and number 7 on the Top 40 Mainstream . It is well known as the opening theme to the U.S. TV show Cops .
  Fact 0.0: Bad Boys is a 1987 song.
  Fact 0.1: Bad Boys is a song by the Jamaican reggae band Inner Circle.
  Fact 0.2: Bad Boys obtained high popularity in the United States after its re-release in 1993.
  Fact 0.3: Bad Boys peaked at number 8 on the Billboard Hot 100.
  Fact 0.4: Bad Boys peaked at number 7 on the Top 40 Mainstream.
  Fact 0.5: Bad Boys is well known as the opening theme to the U.S. TV show Cops.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit
Characters Kim Burgess Antonio Dawson Erin Lindsay Hank Voight Episodes Season 1 5 Chicago Med Characters Episodes Season 1 Other Chicago Justice See also Law &
Order franchise Law & Order : Special Victims Unit Crossovers `` Comic Perversion '' `` Chicago Crossover '' NBC programming ( current and upcoming ) Primetime
American Ninja Warrior ( since 2011 ) America 's Got Talent ( since 2006 ) Better Late Than Never ( since 2016 ) The Blacklist ( since 2013 ) Blindspot ( since
2015 ) The Brave ( since 2017 ) Chicago Fire ( since 2012 ) Chicago Med ( since 2015 ) Chicago P.D. ( since 2014 ) Dateline NBC ( since 1992 ) Ellen 's Game of
Games ( since 2017 ) First Dates ( since 2017 ) The Good Place ( since 2016 ) Great News ( since 2017 ) Hollywood Game Night ( since 2013 ) Law & Order :
Special Victims Unit ( since 1999 ) Law & Order True Crime ( since 2017 ) Little Big Shots ( since 2016 ) Marlon ( since 2017 ) Midnight ,
</item 1>

<item 2>
Jack McCoy
It 's You '' Season 7 Episode 15 : `` Sideshow '' Law & Order : Special Victims Unit Season 1 Episode 15 : `` Entitled '' Season 9 Episode 7 : `` Blinded ''
Season 11 Episode 21 : `` Torch '' Season 19 Episode 13 : `` The Undiscovered Country '' Law & Order : Trial by Jury Episode 1 : `` The Abominable Showman ''
Episode 8 : `` Skeleton '' References ( edit ) Jump up ^ ( 1 ) . New York Landmarks Conservancy . ^ Jump up to : `` Trophy '' . Law & Order . Season 6 . Episode
12 . January 31 , 1996 . NBC . Jump up ^ `` Chosen '' . Law & Order . Season 13 . Episode 11 . January 15 , 2003 . NBC . Jump up ^ `` The Drowned and the Saved
'' . Law & Order . Season 19 . Episode 22 . June 3 , 2009 . NBC . ^ Jump up to : `` Aftershock '' . Law & Order . Season 6 .
</item 2>

<item 3>
Blue Bloods (season 5)
Appearing regularly and receiving `` special guest star '' billing are Gregory Jbara as Deputy Commissioner of Public Information Garrett Moore , Robert
Clohessy as Lt. Sidney Gormley , and Abigail Hawk as Detective Baker , Frank 's primary aide . Main Cast ( edit ) Tom Selleck as Police Commissioner Francis ``
Frank '' Reagan Donnie Wahlberg as Detective Daniel `` Danny '' Reagan Bridget Moynahan as ADA Erin Reagan - Boyle Will Estes as Officer Jamison `` Jamie ''
Reagan Len Cariou as Henry Reagan Amy Carlson as Linda Reagan Sami Gayle as Nicole `` Nicky '' Reagan - Boyle Recurring Cast ( edit ) Marisa Ramirez as
Detective Maria Baez Vanessa Ray as Officer Edit `` Eddie '' Janko Abigail Hawk as Detective Abigail Baker Gregory Jbara as Deputy Commissioner of Public
Information Garrett Moore Robert Clohessy as Lieutenant Sidney Gormley Broadcast ( edit ) The season airs simultaneously on CTV in Canada . In Africa , it began
airing on Dstv on October 23 , 2014 . In the United Kingdom and Ireland , it began on Sky Atlantic on November 5 , 2014 .
</item 3>

<item 4>
Law & Order: Special Victims Unit
Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda
Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13
14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' `` Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice
Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion '' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion
'' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and nominations Law & Order franchise Chicago franchise Chicago Fire
Characters Matthew Casey Kelly Severide Episodes Season 1 5 6 Chicago P.D.
</item 4>

<item 5>
Law & Order: Special Victims Unit (season 19)
Missing or empty title = ( help ) ( hide ) Law & Order : Special Victims Unit Characters Detectives Elliot Stabler Olivia Benson John Munch Monique Jeffries Fin
Tutuola Chester Lake Nick Amaro Amanda Rollins Dominick Carisi Jr . Commanding officers Donald Cragen Olivia Benson Assistant District Attorneys Alexandra Cabot
Casey Novak Kim Greylek Rafael Barba Doctors George Huang Melinda Warner Other characters Barry Moredock Brian Cassidy Elizabeth Donnelly Michael Cutter Sonya
Paxton Jack McCoy Seasons Episodes Season 1 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 Notable episodes `` Payback '' `` 911 '' `` Authority '' `` Cold '' ``
Zebras '' `` Behave '' `` Smoked '' `` Scorched Earth '' `` Justice Denied '' `` Father Dearest '' `` Rhodium Nights '' `` Lost Reputation '' `` Above Suspicion
'' `` Acceptable Loss '' `` Manhattan Vigil '' `` Comic Perversion '' `` Glasgowman 's Wrath '' `` Chicago Crossover '' See also Cast members Awards and
nominations Law & Order franchise Retrieved from `` https://en.
</item 5>

<item 6>
Jack McCoy
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D. Danielle Melnick Seasons 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 Notable episodes `` Prescription for Death ''
`` Everybody 's Favorite Bagman '' `` Manhood '' `` Aftershock '' `` Empire '' `` Mother 's Day '' `` Sunday in the Park with Jorge '' `` Public Service
Homicide '' `` Burn Card '' `` The Drowned and the Saved '' `` Dignity '' `` Fed '' `` Blackmail '' `` Steel - Eyed Death '' `` Boy on Fire '' `` Rubber Room ''
TV film Exiled : A Law & Order Movie See also Episodes Cast Law & Order franchise Retrieved from `` https://en.wikipedia.org/w/index.
</item 6>

<item 7>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 7>

<item 8>
Jack McCoy
( hide ) Law & Order Characters Police Sgt . Max Greevey Sgt . Phil Cerreta Lennie Briscoe Joe Fontana Ed Green Cyrus Lupo Mike Logan Rey Curtis Nick Falco Nina
Cassady Kevin Bernard Captain Donald Cragen Lieutenant Anita Van Buren District attorneys Benjamin Stone Jack McCoy Michael Cutter Paul Robinette Claire Kincaid
Jamie Ross Abbie Carmichael Serena Southerlyn Alexandra Borgia Connie Rubirosa Adam Schiff Nora Lewin Arthur Branch Recurring characters Elizabeth Olivet , Ph.
D . Emil Skoda , M.D. Elizabeth Rodgers , M.D.
</item 8>

<item 9>
Bad Boys (Inner Circle song)
203 . ISBN 1 - 894663 - 96 - 9 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Inner Circle Ian Lewis Roger Lewis Bernard `` Touter ''
Harvey Michael Sterling Lancelot Hall Trevor `` Skatta '' Bonnick Michael `` Ibo '' Cooper Stephen `` Cat '' Coore William Stewart William `` Bunny Rugs ''
Clarke Irvin `` Carrot '' Jarrett Milton `` Prilly '' Hamilton Charles Farquharson Calvin McKenzie Funky Brown Jacob Miller Lester Adderley Norman Grant Rick
Hunt Calton Coffie Dave Gonzales Kris Bentley Jr . Jazz Albums Bad to the Bone ( 1992 ) Singles `` Bad Boys '' `` Sweat ( A La La La La Long ) '' `` Games
People Play '' Related Discography Retrieved from `` https://en.wikipedia.org/w/index.
</item 9>

<item 10>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 10>

<item 11>
Bad Boys (Inner Circle song)
Bad Boys ( Inner Circle song ) - wikipedia Bad Boys ( Inner Circle song ) Jump to : navigation , search `` Bad Boys '' Swedish single picture sleeve , 1990
Single by Inner Circle from the album One Way and Bad Boys / Bad to the Bone B - side `` Sweat ( A La La La La Long ) '' Released 1991 , 1993 Format 7 - inch
single Genre Reggae Length 3 : 52 Label Island Songwriter ( s ) Ian Lewis Audio sample file help `` Bad Boys '' is a 1987 song by the Jamaican reggae band Inner
Circle , which obtained high popularity in the United States after its re-release in 1993 , peaking at number 8 on the Billboard Hot 100 and number 7 on the Top
40 Mainstream . It is well known as the opening theme to the U.S. TV show Cops .
</item 11>

<item 12>
Law & Order: Criminal Intent (season 8)
It is the second spin - off of the long - running crime drama Law & Order , and was created by Dick Wolf and René Balcer . Law & Order : Criminal Intent follows
the New York City Police Department 's Major Case Squad , which investigates high - profile murder cases . Season eight starred Vincent D'Onofrio as Detective
Robert Goren , Kathryn Erbe as Detective Alexandra Eames , Julianne Nicholson as Detective Megan Wheeler , and Eric Bogosian as Captain Danny Ross . Jeff
Goldblum joined the cast as Detective Zack Nichols . The season was executive produced by the following teams : Walon Green and Michael Chernuchin ; Ed
Zuckerman and Tim Lea ; Dick Wolf and Peter Jankowski ; and Norberto Barba , Diana Son , Julie Martin , and Arthur W. Forney . Contents ( hide ) 1 Production 2
Cast 3 Distribution 4 Reception 5 Episodes 6 References Production ( edit ) Law & Order : Criminal Intent is the third series in the crime drama Law & Order
franchise , which was created by Dick Wolf in 1990 .
</item 12>

<item 13>
Law & Order: Special Victims Unit
Served Law & Order : Criminal Intent Law & Order : Legacies Related series Homicide : Life on the Street ( 1993 -- 1999 ) New York Undercover ( 1994 -- 1998 )
Arrest & Trial ( 2000 -- 2001 ) Deadline ( 2000 -- 2001 ) Crime & Punishment ( 2002 -- 2004 ) Conviction ( 2006 ) In Plain Sight ( 2008 -- 2012 ) Chicago
franchise Chicago Fire ( 2012 -- present ) Chicago P.D. ( 2014 -- present ) Chicago Med ( 2015 -- present ) Chicago Justice ( 2017 ) Films Exiled : A Law &
Order Movie ( 1998 ) Homicide : The Movie ( 2000 ) Law & Order : Special Victims Unit Characters Detectives Elliot Stabler Olivia Benson John Munch Monique
Jeffries Fin Tutuola Chester Lake Nick Amaro Amanda Rollins Dominick Carisi Jr .
</item 13>

<item 14>
Law & Order: Criminal Intent (season 8)
TV By the Numbers . Retrieved June 1 , 2011 . Jump up ^ Seidman , Robert ( August 11 , 2009 ) . `` Most Watched week ever for USA '' . TV By the Numbers .
Retrieved June 1 , 2011 . ( hide ) Law & Order : Criminal Intent Characters Police Alexandra Eames Mike Logan Zack Nichols Robert Goren G. Lynn Bishop Carolyn
Barek Megan Wheeler Captain James Deakins Captain Danny Ross Other characters Ron Carver Elizabeth Rodgers Seasons 5 6 7 8 9 10 Notable episodes `` One '' ``
The Good Doctor '' `` Suite Sorrow '' `` Graansha '' `` Happy Family '' `` Stress Position '' `` Weeping Willow '' `` 30 '' `` Amends '' `` Seeds '' ``
Untethered '' `` Senseless '' `` Purgatory '' `` Contract '' `` Assassin '' `` Last Rites '' `` Frame '' `` Rock Star '' `` Faithfully '' `` The Glory That Was
.
</item 14>

<item 15>
Law & Order: Special Victims Unit
Cast and characters ( edit ) Main article : List of Law & Order : Special Victims Unit characters Cast Character Rank / Position Seasons Notes Regular Recurring
Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 ,
17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 --
5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D.
</item 15>

<item 16>
Hawaii Five-0 (2010 TV series, season 8)
later Officer assigned to Five - 0 Task Force , Junior Reigns Ian Anthony Dale as Adam Noshimuri Recurring cast ( edit ) Paige Hurd as Samantha Grover Teilor
Grubbs as Grace Williams Zach Sulzbach as Charlie Williams Shawn Mokuahi Garnett as Flippa Tupuola Chosen Jacobs as Will Grover Al Harrington as Mamo Kahike
Shawn Anthony Thomsen as Pua Kai Claire Forlani as Alicia Brown Andrew Lawrence as Eric Russo Kunal Sharma as Koa Rey Kekoa Kekumano as Nahele Huikala Christine
Ko as Jessie Nomura Guest stars ( edit ) Joey Lawrence as Aaron Wright , brother of world - class hacker Ian Wright Randy Couture as Jason Duclair Bob McCracken
as DEA Agent Chris Reid Casper Van Dien as Roger Niles Chris Vance as Harry Langford ,
</item 16>

<item 17>
Blue Bloods (season 5)
Danny hears a waitress who sounds like one of the robbers . He later visits the woman 's husband and find he has no legs and is also suffering from traumatic
brain injury the result of combat . He tells the detectives he has had numerous delays in approval for treatment from the Veteran 's Administration , but that
his wife was able to come up with $100,000 in a `` fundraiser '' . Danny and Maria realize the bank robbery was the `` fundraiser '' , but they do not let on
the soldier . Danny also finds out the woman was cheating on her husband , he gets photographic proof and he uses it as leverage to get her to confess . Each
member of the group ultimately receives five years in prison , while Danny and Frank are able to pull some strings with the VA to get the soldier treated
immediately . Meanwhile , the work of a guerilla street artist named Spanky ( in the vein of Banksy ) is causing public scares in the form of pop - ups that
emerge from unattended bags . This creates a rift between Garrett and Gormley on how to treat these actions while maintaining the image of the NYPD .
</item 17>

<item 18>
Bad Boys (Inner Circle song)
Chart performance ( edit ) Weekly charts ( edit ) Year Chart Peak position 1991 Finland ( Suomen virallinen lista ) Norway ( VG - lista ) Sweden (
Sverigetopplistan ) Australia ( ARIA ) 25 Austria ( Ö3 Austria Top 40 ) 21 Canada Top Singles ( RPM ) 19 Germany ( Official German Charts ) 35 Ireland ( IRMA )
26 New Zealand ( Recorded Music NZ ) 5 UK Singles ( Official Charts Company ) 52 US Billboard Hot 100 8 US Billboard Hot Dance Music / Maxi - Singles Sales 15
US Billboard Hot R&B Singles 58 US Billboard Rhythmic Top 40 27 US Billboard Top 40 Mainstream 7 2006 US Billboard Hot Ringtones 10 2007 US Billboard Hot
Ringtones 20 Year - end charts ( edit ) Chart ( 1993 ) Rank New Zealand ( Recorded Music NZ ) 15 US Billboard Hot 100 69 In popular culture ( edit ) `` Bad Boys
'' was selected as the theme song to Cops because a field producer for the show happened to be a fan of Inner Circle .
</item 18>

<item 19>
Blue Bloods (season 5)
104 15 `` Power Players '' David M. Barrett Ian Biederman February 13 , 2015 ( 2015 - 02 - 13 ) 515 11.46 When Erin loses a star witness in a case that will
convict mob boss Victor Dano , she and McBride try to get Vincent Rela ( Dan Hedaya ) , a man currently in witness protection , to risk his life and come back
to the city and testify . Jamie and Eddie follow up on a tip from a civilian volunteer named Andy about a man selling drugs near a school . While the officers
try to apprehend the perp , Andy approaches the man and is shot in the foot . The perp then turns the gun toward Eddie , who shoots and kills him . After the
usual hearing , everyone agrees it was a clean shoot , but Jamie can see his partner is having a tough time dealing with her first kill . Meanwhile , Mayor
Poole asks Frank to `` look into '' an arrest that involves the husband of a favorite employee .
</item 19>

<item 20>
Bad Boys (Inner Circle song)
It is well known as the opening theme to the U.S. TV show Cops . Contents ( hide ) 1 History 2 Chart performance 2.1 Weekly charts 2.2 Year - end charts 3 In
popular culture 4 See also 5 References 6 External links History ( edit ) The song was originally released in 1987 on the album One Way and obtained minor
airplay and poor sales . However , in 1992 , it was also included on the Bad to the Bone album , and the song was released as a single in 1993 , after the
unexpected success of their previous international hit single `` Sweat ( A La La La La Long ) '' . `` Bad Boys '' reached number 52 in the United Kingdom and
number 8 in the United States ; in the latter territory , it was certified Gold and sold 600,000 copies . The song was also released as B - side on Inner Circle
's 1992 single `` Sweat ( A La La La La Long ) '' . The song was also released as a single in mid-1991 in Norway ; it peaked at number one for three weeks .
</item 20>
=== END ITEM id=829c23d0a9dfcbae ===

=== ITEM id=ffa4338bdcd1399d ===
Gold sentences and facts:
Sentence 0: The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al - Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world . With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9 mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River .
  Fact 0.0: The Dead Sea is also called יָם הַמֶּלַח (Yam ha-Melah) in Hebrew, which means Sea of Salt.
  Fact 0.1: The Dead Sea is also called البحر الميت (Al-Bahr al-Mayyit) in Arabic.
  Fact 0.2: The Dead Sea is a salt lake.
  Fact 0.3: The Dead Sea is bordered by Jordan to the east.
  Fact 0.4: The Dead Sea is bordered by Israel and Palestine to the west.
  Fact 0.5: The surface and shores of the Dead Sea are 430.5 metres (1,412 ft) below sea level.
  Fact 0.6: The surface and shores of the Dead Sea are Earth's lowest elevation on land.
  Fact 0.7: The Dead Sea is 304 m (997 ft) deep.
  Fact 0.8: The Dead Sea is the deepest hypersaline lake in the world.
  Fact 0.9: In 2011, the Dead Sea had a salinity of 342 g/kg, or 34.2%.
  Fact 0.10: The Dead Sea is 9.6 times as salty as the ocean.
  Fact 0.11: The Dead Sea is one of the world's saltiest bodies of water.
  Fact 0.12: The Dead Sea's salinity makes for a harsh environment in which plants and animals cannot flourish.
  Fact 0.13: The Dead Sea's name comes from its harsh environment in which plants and animals cannot flourish.
  Fact 0.14: The Dead Sea is 50 kilometres (31 mi) long.
  Fact 0.15: The Dead Sea is 15 kilometres (9 mi) wide at its widest point.
  Fact 0.16: The Dead Sea lies in the Jordan Rift Valley.
  Fact 0.17: The main tributary of the Dead Sea is the Jordan River.

Retrieved items:
<item 1>
Dead Sea
Dead Sea - wikipedia Dead Sea Jump to : navigation , search For the novel , see Dead Sea ( novel ) . Dead Sea ים המלח ‬ ( in Hebrew ) البحر الميت ( in Arabic )
A view of the sea from the Israeli shore Location Israel Jordan Palestine Coordinates 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500
Coordinates : 31 ° 30 ′ N 35 ° 30 ′ E ﻿ / ﻿ 31.500 ° N 35.500 ° E ﻿ / 31.500 ; 35.500 Lake type Endorheic Hypersaline Primary inflows Jordan River Primary
outflows None Catchment area 41,650 km ( 16,080 sq mi ) Basin countries Israel Jordan Palestine Max. length 50 km ( 31 mi ) ( northern basin only ) Max . width
15 km ( 9.3 mi ) Surface area 605 km ( 234 sq mi ) ( 2016 ) Average depth 199 m ( 653 ft ) Max .
</item 1>

<item 2>
Dead Sea
In Roman and Byzantine times , sugarcane , henna , and sycamore fig all made the lower Jordan valley wealthy . One of the most valuable products produced by
Jericho was the sap of the balsam tree , which could be made into perfume . By the 19th century , Jericho 's fertility had disappeared . Human settlement There
are several small communities near the Dead Sea . These include Ein Gedi , Neve Zohar and the Israeli settlements in the Megilot Regional Council : Kalya ,
Mitzpe Shalem and Avnat . There is a nature preserve at Ein Gedi , and several Dead Sea hotels are located on the southwest end at Ein Bokek near Neve Zohar .
Highway 90 runs north - south on the Israeli side for a total distance of 565 km ( 351 mi ) from Metula on the Lebanese border in the north to its southern
terminus at the Egyptian border near the Red Sea port of Eilat . Potash City is a small community on the Jordanian side of the Dead Sea , and others including
Suweima .
</item 2>

<item 3>
Dead Sea
There are no outlet streams . The Mujib River , biblical Arnon , is one the larger water sources of the Dead Sea other than the Jordan . The Wadi Mujib valley ,
420 m below the sea level in the southern of Jordan valley , is a biosphere reserve , with an area of 212 km ( 82 sq mi ) . Other more substantial sources are
Wadi Darajeh ( Arabic ) / Nahal Dragot ( Hebrew ) , and Nahal Arugot . Wadi Hasa ( biblical Zered ) is another wadi flowing into the Dead Sea . Rainfall is
scarcely 100 mm ( 4 in ) per year in the northern part of the Dead Sea and barely 50 mm ( 2 in ) in the southern part . The Dead Sea zone 's aridity is due to
the rainshadow effect of the Judaean Mountains . The highlands east of the Dead Sea receive more rainfall than the Dead Sea itself . To the west of the Dead Sea
, the Judaean mountains rise less steeply and are much lower than the mountains to the east .
</item 3>

<item 4>
Dead Sea
Year Water level ( m ) Surface ( km ) 1930 − 390 1050 1980 − 400 680 − 407 675 − 411 670 − 417 662 − 423 655 2016 − 430.5 605 Sources : Israel Oceanographic and
Limnological Research , Haaretz , Jewish Virtual Library , Jordan Valley Authority . In October 2009 , the Jordanians announced accelerated plans to extract
around 300 million cubic metres ( 11 billion cubic feet ) of water per year from the Red Sea , desalinate it for use as fresh water and send the waste water to
the Dead Sea by tunnel , despite concerns about inadequate time to assess the potential environmental impact . According to Jordan 's minister for water ,
General Maysoun Zu'bi , this project could be considered as the first phase of the Red Sea -- Dead Sea Water Conveyance . In December 2013 , Israel , Jordan and
the Palestinian Authority signed an agreement for laying a water pipeline to link the Red Sea with the Dead Sea . The pipeline will be 180 km ( 110 mi ) long
and is estimated to take up to five years to complete .
</item 4>

<item 5>
Dead Sea
With a salinity of 342 g / kg , or 34.2 % , ( in 2011 ) , it is 9.6 times as salty as the ocean and one of the world 's saltiest bodies of water . This salinity
makes for a harsh environment in which plants and animals can not flourish , hence its name . The Dead Sea is 50 kilometres ( 31 mi ) long and 15 kilometres ( 9
mi ) wide at its widest point . It lies in the Jordan Rift Valley , and its main tributary is the Jordan River . The Dead Sea has attracted visitors from around
the Mediterranean basin for thousands of years . It was one of the world 's first health resorts ( for Herod the Great ) , and it has been the supplier of a
wide variety of products , from asphalt for Egyptian mummification to potash for fertilisers . People also use the salt and the minerals from the Dead Sea to
create cosmetics and herbal sachets . The Dead Seawater has a density of 1.24 kg / litre , which makes swimming similar to floating . The Dead Sea is receding
at an alarming rate .
</item 5>

<item 6>
Dead Sea
The Greeks called it Lake Asphaltites ( Attic Greek ἡ Θάλαττα ἀσφαλτῖτης , hē Thálatta asphaltĩtēs , `` the Asphaltite sea '' ) . Geography Satellite photograph
showing the location of the Dead Sea east of the Mediterranean Sea The Dead Sea is an endorheic lake located in the Jordan Rift Valley , a geographic feature
formed by the Dead Sea Transform ( DST ) . This left lateral - moving transform fault lies along the tectonic plate boundary between the African Plate and the
Arabian Plate . It runs between the East Anatolian Fault zone in Turkey and the northern end of the Red Sea Rift offshore of the southern tip of Sinai . It is
here that the Upper Jordan River / Sea of Galilee / Lower Jordan River water system comes to an end . The Jordan River is the only major water source flowing
into the Dead Sea , although there are small perennial springs under and around the Dead Sea , forming pools and quicksand pits along the edges . There are no
outlet streams .
</item 6>

<item 7>
Dead Sea
depth 298 m ( 978 ft ) ( elevation of deepest point , 728 m BSL ( below sea level ) , minus current surface elevation ) Water volume 114 km ( 27 cu mi ) Shore
length 135 km ( 84 mi ) Surface elevation − 430.5 m ( − 1,412 ft ) ( 2016 ) References Shore length is not a well - defined measure . Play media Short video
about the Dead Sea from the Israeli News Company The Dead Sea ( Hebrew : יָם הַמֶּלַח ‬ Yam ha - Melah lit . Sea of Salt ; Arabic : البحر الميت ‎ Al - Bahr al -
Mayyit ) is a salt lake bordered by Jordan to the east and Israel and Palestine to the west . Its surface and shores are 430.5 metres ( 1,412 ft ) below sea
level , Earth 's lowest elevation on land . The Dead Sea is 304 m ( 997 ft ) deep , the deepest hypersaline lake in the world .
</item 7>

<item 8>
Dead Sea
Along the southwestern side of the lake is a 210 m ( 700 ft ) tall halite formation called `` Mount Sodom '' . Natural History There are two contending
hypotheses about the origin of the low elevation of the Dead Sea . The older hypothesis is that the Dead Sea lies in a true rift zone , an extension of the Red
Sea Rift , or even of the Great Rift Valley of eastern Africa . A more recent hypothesis is that the Dead Sea basin is a consequence of a `` step - over ''
discontinuity along the Dead Sea Transform , creating an extension of the crust with consequent subsidence . Around 3.7 million years ago , what is now the
valley of the Jordan River , Dead Sea , and the northern Wadi Arabah was repeatedly inundated by waters from the Mediterranean Sea . The waters formed in a
narrow , crooked bay that is called by geologists the Sedom Lagoon , which was connected to the sea through what is now the Jezreel Valley . The floods of the
valley came and went depending on long - scale climate change . The Sedom Lagoon deposited beds of salt that eventually became 2.5 km ( 1.55 mi ) thick .
</item 8>

<item 9>
Dead Sea
In January 2015 it was reported that the level of water is now dropping by 1 m ( 3 ft ) a year . On 27 November 2016 , it was announced that the Jordanian
government is shortlisting five consortiums to implement the project . Jordan 's ministry of Water and Irrigation said that the $100 million first phase of the
project will begin construction in the first quarter of 2018 , and will be completed by 2021 . Views in 1972 , 1989 , and 2011 compared See also Red Sea -- Dead
Sea Water Conveyance Aral Sea Dead Sea Works Great Salt Lake List of drying lakes List of places on land with elevations below sea level Mediterranean -- Dead
Sea Canal Benjamin Elazari Volcani World Discoveries III : Dead Sea References ^ Jump up to : `` Virtual Israel Experience : The Dead Sea '' . Jewish Virtual
Library . Retrieved 21 January 2013 . ^ Jump up to : `` The Dead Sea Is Dying Fast : Is It Too Late to Save It , or Was It Always a Lost Cause ? '' . Haaretz. 7
October 2016 .
</item 9>

<item 10>
Dead Sea
The Jordan Times . 10 July 2016 . Retrieved 12 July 2016 . Jump up ^ `` Google Street View '' . Jump up ^ `` Wealth From The Dead Sea '' . Popular Mechanics .
Chicago : Hearst Magazines . 54 ( 5 ) : 794 -- 798 . November 1930 . Jump up ^ Hurlbert , Stuart H. ( 6 December 2012 ) . `` Saline Lakes V : Proceedings of the
Vth International Symposium on Inland Saline Lakes , held in Bolivia , 22 -- 29 March 1991 '' . Springer Science & Business Media -- via Google Books . Jump up
^ Schechter , Asher ( 14 April 2013 ) . `` Who Really Owns the Dead Sea ? '' -- via Haaretz . Jump up ^ `` Overview of Middle East Water Resources_Dead Sea '' .
Jewish Virtual Library . December 1998 . Retrieved 31 May 2014 . Jump up ^ C. Klein ; A. Flohn . Contribution to the Knowledge in the Fluctuations of the Dead
Sea Level . 38 .
</item 10>
=== END ITEM id=ffa4338bdcd1399d ===

=== ITEM id=3ecb407fa7f6e803 ===
Gold sentences and facts:
Sentence 0: It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which often involves group A red cells being given to a patient with group O type blood . Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
  Fact 0.0: The condition is also known as an immediate hemolytic transfusion reaction
  Fact 0.1: The reaction is a medical emergency
  Fact 0.2: The reaction results from rapid destruction of the donor red blood cells by host antibodies
  Fact 0.3: The host antibodies involved are IgG and IgM
  Fact 0.4: The reaction is usually related to ABO blood group incompatibility
  Fact 0.5: The most severe ABO incompatibility often involves group A red cells being given to a patient with group O type blood
  Fact 0.6: Properdin binds to complement C3 in the donor blood
  Fact 0.7: Properdin's binding facilitates the reaction through the alternate pathway cascade
  Fact 0.8: The donor cells become coated with IgG
  Fact 0.9: The IgG-coated donor cells are subsequently removed by macrophages in the reticuloendothelial system (RES)
  Fact 0.10: Jaundice may also occur
  Fact 0.11: Disseminated intravascular coagulation (DIC) may also occur
  Fact 0.12: The most common cause of the reaction is clerical error
  Fact 0.13: Clerical error means the wrong unit of blood being given to the patient

Retrieved items:
<item 1>
Acute hemolytic transfusion reaction
Acute hemolytic transfusion reaction - wikipedia Acute hemolytic transfusion reaction Jump to : navigation , search This article may be too technical for most
readers to understand . Please help improve it to make it understandable to non-experts , without removing the technical details . ( January 2018 ) ( Learn how
and when to remove this template message ) An acute hemolytic transfusion reaction ( AHTR ) is a type of transfusion reaction that is associated with hemolysis
. It occurs very soon after the transfusion , and within 24 hrs post-transfusion . It can occur quickly upon transfusing a few milliliters , or up to 1 -- 2
hours post-transfusion . It is also known as an `` immediate hemolytic transfusion reaction '' . This is a medical emergency as it results from rapid
destruction of the donor red blood cells by host antibodies ( IgG , IgM ) . It is usually related to ABO blood group incompatibility - the most severe of which
often involves group A red cells being given to a patient with group O type blood .
</item 1>

<item 2>
Menstruation
About half of menstrual fluid is blood . This blood contains sodium , calcium , phosphate , iron , and chloride , the extent of which depends on the woman . As
well as blood , the fluid consists of cervical mucus , vaginal secretions , and endometrial tissue . Vaginal fluids in menses mainly contribute water , common
electrolytes , organ moieties , and at least 14 proteins , including glycoproteins . Many mature females notice blood clots during menstruation . These appear
as clumps of blood that may look like tissue . If there are questions ( for example , was there a miscarriage ? ) , examination under a microscope can confirm
if it was endometrial tissue or pregnancy tissue ( products of conception ) that was shed . Sometimes menstrual clots or shed endometrial tissue is incorrectly
thought to indicate an early - term miscarriage of an embryo . An enzyme called plasmin -- contained in the endometrium -- tends to inhibit the blood from
clotting . The amount of iron lost in menstrual fluid is relatively small for most women . In one study , premenopausal women who exhibited symptoms of iron
deficiency were given endoscopies.
</item 2>

<item 3>
Acute hemolytic transfusion reaction
Macrophages then recognise these IgG antibodies and engulf these red blood cells , removing the red blood cells from the blood circulation into liver and spleen
. These red blood cells are then destroyed by macrophages in these organs . Anti-Rh antibodies most commonly directed this type of reaction . This process is
much more controlled when compared with intravascular haemolysis . Liver has adequate capacity in processing the bilirubin . Therefore , jaundice rarely occurs
. Signs and symptoms ( edit ) Early signs are fever , low blood pressure , anxiety , and red - colored urine . Late signs are generalized bleeding , caused by
disseminated intravascular coagulation , and low blood pressure . Laboratory assessment is based on a positive Direct Antiglobulin Test ( DAT ) , a decrease in
serum haptoglobin , and an increase in blood levels of the enzyme lactate dehydrogenase and indirect bilirubin levels . Pathophysiology ( edit ) Immune mediated
( edit ) This may be caused by preformed IgM anti-A , anti-B or both .
</item 3>

<item 4>
Acute hemolytic transfusion reaction
, lactated Ringer 's solution or normal saline ) , and osmotic diuresis with mannitol . If DIC is documented and bleeding requires treatment , transfusions of
frozen plasma , pooled cryoprecipitates for fibrinogen , and / or platelet concentrates may be indicated . In case of non-antibody mediated AHR This does not
require rigorous management . Diuresis induced by an infusion of normal saline until the intense red color of hemoglobinuria ceases is usually adequate
treatment . Prognosis ( edit ) The major complication is that the hemoglobin , released by the destruction of red blood cells , may cause acute kidney failure (
also known as the `` oliguric phase '' ) . About 20 deaths occur annually in the US due to AHTR .
</item 4>

<item 5>
Retina
Recombinant adeno - associated virus ( rAAV ) vectors possess a number of features that render them ideally suited for retinal gene therapy , including a lack
of pathogenicity , minimal immunogenicity , and the ability to transduce postmitotic cells in a stable and efficient manner . rAAV vectors are increasingly
utilized for their ability to mediate efficient transduction of retinal pigment epithelium ( RPE ) , photoreceptor cells and retinal ganglion cells . Each cell
type can be specifically targeted by choosing the appropriate combination of AAV serotype , promoter , and intraocular injection site . Several clinical trials
have already reported positive results using rAAV to treat Leber 's congenital amaurosis , showing that the therapy was both safe and effective . There were no
serious adverse events , and patients in all three studies showed improvement in their visual function as measured by a number of methods . The methods used
varied among the three trials , but included both functional methods such as visual acuity and functional mobility as well as objective measures that are less
susceptible to bias , such as the pupil 's ability to respond to light and improvements on functional MRI .
</item 5>

<item 6>
Acute hemolytic transfusion reaction
The 2014 Annual SHOT Report ( 2015 ) ( PDF ) . SHOT . ISBN 978 - 0 - 9558648 - 7 - 2 . ^ Jump up to : Laura , Dean ( 2005 ) . Blood Groups and Red Cell Antigens
. Bethesda , United States : National Center for Biotechnology Information . Retrieved 4 October 2017 . Jump up ^ Harrison 's Principles of Internal Medicine (
18th ed . ) . p. 954 . Jump up ^ `` Transfusion Reactions '' . Retrieved 19 November 2012 . Jump up ^ `` Complications of Transfusion : Transfusion Medicine :
Merck Manual Professional '' .
</item 6>

<item 7>
Cellular respiration
Glycolysis can be literally translated as `` sugar splitting '' . Oxidative decarboxylation of pyruvate Main article : Pyruvate decarboxylation Pyruvate is
oxidized to acetyl - CoA and CO by the pyruvate dehydrogenase complex ( PDC ) . The PDC contains multiple copies of three enzymes and is located in the
mitochondria of eukaryotic cells and in the cytosol of prokaryotes . In the conversion of pyruvate to acetyl - CoA , one molecule of NADH and one molecule of CO
is formed . Citric acid cycle Main article : Citric acid cycle This is also called the Krebs cycle or the tricarboxylic acid cycle . When oxygen is present ,
acetyl - CoA is produced from the pyruvate molecules created from glycolysis . Once acetyl - CoA is formed , aerobic or anaerobic respiration can occur . When
oxygen is present , the mitochondria will undergo aerobic respiration which leads to the Krebs cycle .
</item 7>

<item 8>
Blood type distribution by country
Retrieved 2010 - 11 - 19 . Jump up ^ Tipos Sanguíneos Archived 9 March 2013 at the Wayback Machine . Jump up ^ Canadian Blood Services - Société canadienne du
sang . `` Types & Rh System , Canadian Blood Services '' . Retrieved 2010 - 11 - 19 . Jump up ^ - ΚENTΡΟ ΑΙΜΑΤΟΣ Jump up ^ Czech Red Cross . `` Podíl krevních
skupin v populaci České republiky '' . Archived from the original on 24 June 2009 . Retrieved 2011 - 03 - 18 . Jump up ^ Frequency of major blood groups in the
Danish population . Jump up ^ `` ¿ Por qué donar Sangre ? ¡ Para Salvar Vidas ! '' ( Why donate blood ? to save lives ! ) . Cruz Roja Salvadoreña ( in Spanish )
. Retrieved 2017 - 11 - 23 .
</item 8>

<item 9>
Acute hemolytic transfusion reaction
Properdin then binds to complement C3 in the donor blood , facilitating the reaction through the alternate pathway cascade . The donor cells also become coated
with IgG and are subsequently removed by macrophages in the reticuloendothelial system ( RES ) . Jaundice and disseminated intravascular coagulation ( DIC ) may
also occur . The most common cause is clerical error ( i.e. the wrong unit of blood being given to the patient ) .
</item 9>

<item 10>
Acute hemolytic transfusion reaction
Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>

<item 11>
Acute hemolytic transfusion reaction
ISBN 1 - 4051 - 3649 - 9 . Jump up ^ Molthan L , Matulewicz TJ , Bansal - Carver B , Benz EJ ( 1984 ) . `` An immediate hemolytic transfusion reaction due to
anti-C and a delayed hemolytic transfusion reaction due to anti-Ce + e : hemoglobinemia , hemoglobinuria and transient impaired renal function '' . Vox Sang. 47
( 5 ) : 348 -- 53 . doi : 10.1111 / j. 1423 - 0410.1984. tb04138. x . PMID 6438912 . Jump up ^ `` The 2011 National Blood Collection and Utilization Survey
Report '' ( PDF ) . Department of Health and Human Services . Retrieved 21 January 2016 . Jump up ^ Bolton - Maggs , PHB ; Poles , D ; et al . ( The Serious
Hazards of Transfusion ( SHOT ) Steering Group ) ( 2015 ) . The 2014 Annual SHOT Report ( 2015 ) ( PDF ) .
</item 11>

<item 12>
Acute hemolytic transfusion reaction
the wrong unit of blood being given to the patient ) . Contents ( hide ) 1 Epidemiology 2 Types 2.1 Intravascular haemolysis 2.2 Extravascular haemolysis 3
Signs and symptoms 4 Pathophysiology 4.1 Immune mediated 4.2 Non-immune mediated 5 Diagnosis 5.1 Differential diagnoses 6 Management 7 Prognosis 8 Epidemiology
9 References Epidemiology ( edit ) In the USA in 2011 there were 48 episodes of acute hemolysis due to a mismatch in ABO blood type ( 1 in 495,207 blood
components transfused ) and 168 episodes of hemolysis due to other causes ( 1 in 124,525 blood components transfused ) . In the UK in 2014 there were 18
episodes of hemolysis due to other causes ( 1 in 147,972 blood components transfused ) . Types ( edit ) Acute hemolytic transfusion reactions are divided into
two types .
</item 12>

<item 13>
Acute hemolytic transfusion reaction
( hide ) Complications of surgical and medical care ( T80 -- T88 , 996 -- 999 ) Transfusion reactions Transfusion hemosiderosis TRALI TACO TA - GvHD FNHTR Acute
/ Delayed hemolytic transfusion reaction Vaccine injury Eczema vaccinatum Other Serum sickness Malignant hyperthermia Herxheimer reaction Graft - versus - host
disease Retrieved from `` https://en.wikipedia.org/w/index.php?title=Acute_hemolytic_transfusion_reaction&oldid=821817747 '' Categories : Transfusion reactions
Complications of surgical and medical care Transfusion medicine Hidden categories : Wikipedia articles that are too technical from January 2018 All articles
that are too technical Articles needing expert attention from January 2018 All articles needing expert attention Talk Contents About Wikipedia Add links This
page was last edited on 22 January 2018 , at 20 : 29 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may
apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc.
</item 13>

<item 14>
Acute hemolytic transfusion reaction
Types ( edit ) Acute hemolytic transfusion reactions are divided into two types . Intravascular haemolysis ( edit ) The most common cause of this reaction is
ABO blood groups incompatibility , secondary to human errors . In this process , the donor 's red blood cells are destroyed by recipient 's preformed antibodies
through the activation of complement system . Thus , the donor 's red blood cells break open and releases haemoglobin into the blood . The haemoglobin is then
excreted into urine , causes haemoglobinuria . Meanwhile , haemoglobin can also pass through the liver system and process into bilirubin , which accumulates
under the skin , causing jaundice . The release of red blood cell debris and the activation of complement system causes uncontrolled clotting ( disseminated
intravascular coagulation ) and circulatory shock . Extravascular haemolysis ( edit ) In this case , the donor 's red blood cells are recognised and bound to
IgG antibodies .
</item 14>

<item 15>
Blood type distribution by country
Jump up ^ `` Blood Type Frequencies by Country including the Rh Factor '' . Jump up ^ `` Irish Blood Transfusion Service - Irish Blood Group Type Frequency
Distribution '' . Irish Blood Transfusion Service . Retrieved 2009 - 11 - 07 . Jump up ^ `` The national rescue service in Israel '' ( in Hebrew ) . Mdais.org .
Archived from the original on 26 November 2010 . Retrieved 2010 - 11 - 19 . Jump up ^ `` Blood Types in Jamaica '' . National Blood Transfusion Service .
Retrieved 2017 - 11 - 23 . Jump up ^ `` 血液 の 知識 '' . Japanese Red Cross Society . Archived from the original on 2012 - 07 - 29 . Retrieved 2012 - 08 - 07 . Jump
up ^ `` Croix Rouge '' . Retrieved 2017 - 01 - 21 . Jump up ^ `` Voorraad Erytrocytenconcentraten Bij Sanquin '' ( in Dutch ) .
</item 15>

<item 16>
Blood type distribution by country
Archived from the original on 26 June 2009 . Retrieved 2009 - 03 - 27 . Jump up ^ `` What are Blood Groups ? '' . NZ Blood . Retrieved 2010 - 11 - 19 . Jump up
^ `` Hva er en blodtype ? '' ( What is a blood type ? ) ( in Norwegian ) . Retrieved 2014 - 09 - 23 . Jump up ^ `` Philippine Red Cross '' . Retrieved 2014 - 07
- 15 . Jump up ^ `` Regionalne Centrum Krwiodawstwa i Krwiolecznictwa we Wroclawiu '' ( in Polish ) . Rckik.wroclaw.pl. 2010 - 09 - 02 . Retrieved 2010 - 11 -
19 . Jump up ^ `` Portuguese Blood Institute '' ( in Portuguese ) .
</item 16>

<item 17>
Blood type distribution by country
Blood.co.uk . Retrieved 2017 - 07 - 30 . Jump up ^ `` Blood Types in the U.S '' . Archived from the original on 2011 - 07 - 19 . Retrieved 2011 - 07 - 19 . CS1
maint : BOT : original - url status unknown ( link ) Jump up ^ `` preguntas - frecuentes '' ( in Spanish ) . Retrieved 2014 - 09 - 23 . Jump up ^ `` Racial and
ethnic distribution of ABO blood types '' . Bloodbook.com . Retrieved 2010 - 08 - 01 . Jump up ^ Blood Transfusion Division , United States Army Medical
Research Laboratory ( 1971 ) . Selected contributions to the literature of blood groups and immunology. 1971 v. 4 .
</item 17>

<item 18>
Rigor mortis
In rigor mortis myosin heads continue binding with the active sites of actin proteins via adenosine diphosphate ( ADP ) , and the muscle is unable to relax
until further enzyme activity degrades the complex . Normal relaxation would occur by replacing ADP with ATP , which would destabilize the myosin - actin bond
and break the cross-bridge . However , as ATP is absent , there must be a breakdown of muscle tissue by enzymes ( endogenous or bacterial ) during decomposition
. As part of the process of decomposition , the myosin heads are degraded by the enzymes , allowing the muscle contraction to release and the body to relax .
Decomposition of the myofilaments occurs 48 to 60 hours after the peak of rigor mortis , which occurs approximately 13 hours after death . Physical Changes (
edit ) At the time of death , a condition called `` primary flaccidity '' occurs . Following this , the muscles stiffen in rigor mortis . All muscles in the
body are affected . Starting between two and six hours following death , rigor mortis begins with the eyelids , neck , and jaw .
</item 18>

<item 19>
Acute hemolytic transfusion reaction
About 20 deaths occur annually in the US due to AHTR . Epidemiology ( edit ) Acute hemolytic , immune mediated ( fatal ) - 1 per 250,000 - 600,000 Acute
hemolytic , immune mediated ( nonfatal ) - 1 per 6000 - 33,000 Acute hemolytic , nonimmune - Infrequent References ( edit ) Jump up ^ Covin RB , Evans KS ,
Olshock R , Thompson HW ( 2001 ) . `` Acute hemolytic transfusion reaction caused by anti-Coa '' . Immunohematology. 17 ( 2 ) : 45 -- 9 . PMID 15373591 . Jump
up ^ Hoffbrand , A.V. ; P.A.H. Moss ; J.E. Pettit ( 2006 ) . Essential Haematology : 5th Edition . Blackwell Publishing . ISBN 1 - 4051 - 3649 - 9 .
</item 19>

<item 20>
Acute hemolytic transfusion reaction
It may also be caused by other non-ABO IgG antibodies such as Rh , Kell , or Duffy . The former results in a severe intravascular hemolysis and the latter
typically causes extravascular hemolysis . The reactions are mediated by cytokines like TNF , IL - 8 , monocyte chemoattractant protein , IL - 1 etc .
Non-immune mediated ( edit ) These occur when RBCs are damaged before transfusion , resulting in hemoglobinemia and hemoglobinuria . Clinical symptoms are nil
or milder . Diagnosis ( edit ) Differential diagnoses ( edit ) Disseminated intravascular coagulation Hemolytic anemia Pulmonary edema Septic shock Management (
edit ) In case of antibody - mediated acute hemolytic transfusion reactions , Immediately discontinue the transfusion while maintaining venous access for
emergency management . Anticipate low blood pressure , kidney failure , and DIC . Prophylactic measures to reduce the risk of renal failure may include low -
dose dopamine , vigorous hydration with intravenous crystalloid solutions ( e.g.
</item 20>
=== END ITEM id=3ecb407fa7f6e803 ===
