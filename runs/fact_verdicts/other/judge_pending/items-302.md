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

=== ITEM id=c1f8137d518700d1 ===
Gold sentences and facts:
Sentence 0: On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the Great Power to restore the Command Center and resurrect Zordon .
  Fact 0.0: On Earth, Ivan's Ecto-Morphicons are completely unearthed.
  Fact 0.1: Ivan unleashes the Ecto-Morphicons on Angel Grove.
  Fact 0.2: Ivan orders the parents to commit suicide at the construction site.
  Fact 0.3: Fred, Bulk, Skull and the other kids head to the construction site to save their parents.
  Fact 0.4: The Rangers return with their new animal-themed Ninja Zords.
  Fact 0.5: The Rangers destroy one of Ivan's Ecto-Morphicons.
  Fact 0.6: Ivan takes control of the other Ecto-Morphicon.
  Fact 0.7: Ivan battles the Rangers himself.
  Fact 0.8: The Rangers lead Ivan into space, right into the path of Ryan's Comet.
  Fact 0.9: Ryan's Comet destroys Ivan.
  Fact 0.10: Ivan's destruction breaks the hypnosis.
  Fact 0.11: The parents are reunited with their children.
  Fact 0.12: The Rangers use the Great Power to restore the Command Center.
  Fact 0.13: The Rangers use the Great Power to resurrect Zordon.

Retrieved items:
<item 1>
Mighty Morphin Power Rangers: The Movie
When Fred Kelman , a friend of the Rangers ' , discovers his father missing , he finds him working at the construction site and discovers Ivan 's plans . On
Phaedos , the Rangers are almost killed by the Tengu , but are rescued by Dulcea , Phaedos ' Master Warrior . She initially tells them to leave for their own
safety , but after hearing of Zordon 's plight , she agrees to help them and takes them to an ancient ruined temple where the Rangers will have to overcome
obstacles to acquire the power of the Ninjetti . Dulcea awakens each Rangers ' animal spirit : Aisha is the bear , Rocky is the ape , Billy is the wolf ,
Kimberly is the crane , Adam is the frog and Tommy is the falcon . The Rangers make their way to the Monolith housing the Great Power , defeating its guardians
, and retrieve the Great Power . On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to
commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents .
</item 1>

<item 2>
Rogue (comics)
Sauron Masque Thornn Fatale Random Aurora Post Sabre Sabretooth Fever Pitch Juggernaut Domino Related topics List of Brotherhood of Mutants members X-Men X-Men
Creators : Stan Lee Jack Kirby Original members Professor X Cyclops Iceman Beast Angel Phoenix Later members Anole Ariel Armor Aurora Banshee Bishop Blindfold
Blink Boom - Boom Box Cable Cannonball Chamber Changeling Cipher Cloak and Dagger Colossus Cypher Darwin Dazzler Deadpool Doctor Nemesis Domino Dust Elixir
Fantomex Firestar Forge Frenzy Emma Frost Gambit Gentle Graymalkin Havok Hellion Hepzibah Hope Husk Ink Joseph Jubilee Karma Lady Mastermind Lifeguard Lockheed
Longshot Maggott Magik Magma Magneto Marrow Mercury Mimic Moonstar Mystique Namor Nightcrawler Northstar Omega Sentinel Petra Pixie Polaris Prodigy Psylocke
Revanche Rockslide Rogue Sabretooth Sage Shadowcat Slipstream Spyke Stacy X Storm Rachel Summers Sunfire Sunspot Surge Sway Thunderbird ( John Proudstar )
Thunderbird ( Neal Shaara ) Warlock Warpath Wolf Cub Wolverine X-23 X-Man Shen Xorn Secondary teams Alpha Squadron Excalibur Generation X New
</item 2>

<item 3>
Mighty Morphin Power Rangers: The Movie
Force ( 2002 ) Ninja Storm ( 2003 ) Dino Thunder ( 2004 ) S.P.D.
</item 3>

<item 4>
Mighty Morphin Power Rangers: The Movie
The New York Times . Retrieved 2010 - 08 - 07 . Jump up ^ `` Mighty Morphin Power Rangers : The Movie '' . RogerEbert.com . June 30 , 1995 . Retrieved 2010 - 08
- 07 . Jump up ^ Lasalle , Mick ( 1995 - 06 - 30 ) . `` Mighty Mindless ' Rangers ' '' . San Francisco Chronicle . Retrieved 2010 - 08 - 25 . External links (
edit ) Mighty Morphin Power Rangers : The Movie on IMDb Power Rangers Media TV series Saban Entertainment Mighty Morphin Power Rangers ( 1993 -- 1995 ; 2010 )
Season 1 2010 re-version Alien Rangers ( 1996 ) Zeo ( 1996 ) Episodes Turbo ( 1997 ) Episodes in Space ( 1998 ) Episodes Lost Galaxy ( 1999 ) Episodes
Lightspeed Rescue ( 2000 ) Episodes Time Force ( 2001 ) Episodes Disney Wild Force ( 2002 ) Episodes Ninja Storm ( 2003 ) Episodes Dino Thunder ( 2004 )
Episodes S.P.D. (
</item 4>

<item 5>
Mighty Morphin Power Rangers: The Movie
The Pink Ranger David Yost as Billy Cranston , The Blue Ranger Paul Schrier as Farkas `` Bulk '' Bulkmeier Jason Narvy as Eugene `` Skull '' Skullovitch Paul
Freeman as Ivan Ooze Gabrielle Fitzpatrick as Dulcea Nicholas Bell as Zordon Peta - Maree Rixon as Alpha 5 Jean Paul Bell as Mordant Kerry Casey as Goldar Mark
Ginther as Lord Zedd Julia Cortez as Rita Repulsa Jamie Croft as Fred Kelman Paul Goddard and Robert Simper as Construction workers Voices ( edit ) Kerrigan
Mahan as Goldar Robert L. Manahan as Zordon Robert Axelrod as Lord Zedd Barbara Goodson as Rita Repulsa Richard Wood as Alpha 5 Martin G. Metcalf as Mordant
Music ( edit ) See also : Mighty Morphin Power Rangers The Movie : Original Soundtrack Album and Mighty Morphin Power Rangers The Movie : Original Motion
Picture Score Adaptations in other media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable
sources . Unsourced material may be challenged and removed .
</item 5>

<item 6>
Mighty Morphin Power Rangers: The Movie
He felt that the characters , with the exception of Ivan Ooze , lacked personalities , and that the scenes of monsters rampaging through the city hearkened back
to the worst Japanese monster films . Mick LaSalle of the San Francisco Chronicle found the fights `` only adequately choreographed , '' called the battle in
the climax `` a complete disaster '' and stating that it made no sense in timing , that protagonists were not very intelligent , and the actors playing them
unremarkable . Home media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) The film was released on VHS and LaserDisc in late
1995 and then as a double feature with 1997 's Turbo : A Power Rangers Movie on a double - sided DVD in 2001 by 20th Century Fox Home Entertainment . Bonus
features included a theatrical trailer and a `` Making Of '' featurette . The film was then released separately on a single - sided DVD in 2003 .
</item 6>

<item 7>
Mighty Morphin Power Rangers: The Movie
Much like the television season that followed the release , it used concepts from the Japanese Super Sentai series Kyoryu Sentai Zyuranger , Ninja Sentai
Kakuranger . It is the first Power Rangers production from Saban Entertainment not to feature any archived footage from Super Sentai . Filming took place in and
around Sydney and Queensland , Australia . It was released by 20th Century Fox on June 30 , 1995 . The film grossed $66.43 million worldwide , but received
middling and polarizing reviews from critics . Contents ( hide ) 1 Plot 2 Cast 2.1 Voices 3 Music 4 Adaptations in other media 5 Release 5.1 Critical reception
6 Home media 7 References 8 External links Plot ( edit ) The Power Rangers participate with Bulk and Skull in a charity skydive for the Angel Grove observatory
, in anticipation of Ryan 's Comet which is scheduled to pass by in two days . Bulk and Skull miss the target landing zone and accidentally land on a
construction site where a giant egg has been unearthed .
</item 7>

<item 8>
Mighty Morphin Power Rangers: The Movie
Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) . `` The Sky 's the Limit at Box Office Movies : A total of about $154 million in receipts sets a five - day record
. ` Apollo 13 ' is atop the field with $38.5 million '' . The Los Angeles Times . Retrieved 2010 - 10 - 30 . Jump up ^ `` Mighty Morphin Power Rangers : The
Movie ( 1995 ) '' . Rotten Tomatoes . Retrieved 2015 - 12 - 21 . Jump up ^ Thomas , Kevin ( 1995 - 06 - 30 ) . `` A Dazzling Leap From TV to Big Screen for '
Rangers ' '' . Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ James , Caryn ( 1995 - 06 - 30 ) . `` FILM REVIEW ; For Power Rangers , Bikinis Are Not
The Issue '' . The New York Times . Retrieved 2010 - 08 - 07 .
</item 8>

<item 9>
Mighty Morphin Power Rangers: The Movie
Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) Four different video game titles based on
the film were released for the Super NES , Sega Genesis , Game Boy , and Game Gear . Marvel Comics released a comic book adaptation and a photo comic book
adaptation of the film in September 1995 . The comic book was printed with two different covers : one featuring fully morphed Rangers and the other featuring
them in their Ninjetti uniforms . Release ( edit ) In its opening weekend , the film earned $13,104,788 , coming in fourth behind Apollo 13 and holdovers
Pocahontas and Batman Forever . It ultimately grossed $66,433,194 against a $15 million budget , making it a financial success . Critical reception ( edit ) The
film holds a 41 % `` Rotten '' rating based on 34 reviews on the review aggregator website Rotten Tomatoes , though there is no summarized consensus given for
it .
</item 9>

<item 10>
Mighty Morphin Power Rangers: The Movie
Mighty Morphin Power Rangers : the Movie - wikipedia Mighty Morphin Power Rangers : the Movie Jump to : navigation , search `` Power Rangers : The Movie ''
redirects here . For the 2015 fan film , see Power / Rangers . For the 2017 film , see Power Rangers ( film ) .
</item 10>

<item 11>
Mighty Morphin Power Rangers: The Movie
( 2005 ) Episodes Mystic Force ( 2006 ) Episodes Operation Overdrive ( 2007 ) Episodes Jungle Fury ( 2008 ) Episodes RPM ( 2009 ) Episodes Saban Brands Samurai
& Super Samurai ( 2011 -- 2012 ) Season 1 Megaforce & Super Megaforce ( 2013 -- 2014 ) Season 1 Dino Charge & Dino Super Charge ( 2015 -- 2016 ) Season 1 Ninja
Steel & Super Ninja Steel ( 2017 -- 2018 ) Season 1 Beast Morphers ( 2019 ) Films Mighty Morphin Power Rangers : The Movie ( 1995 ) Turbo : A Power Rangers
Movie ( 1997 ) Saban 's Power Rangers ( 2017 ) Web series Power Rangers Hyperforce ( 2017 -- 2018 ) Video games Mighty Morphin Power Rangers ( 1994 ) The Movie
( 1995 ) The Fighting Edition ( 1995 ) Zeo : Battle Racers ( 1996 ) Lightspeed Rescue ( 2000 ) Time Force ( 2001 ) Wild Force ( 2002 ) Ninja Storm ( 2003 ) Dino
Thunder ( 2004
</item 11>

<item 12>
Mighty Morphin Power Rangers: The Movie
Kevin Thomas of the Los Angeles Times thought it was characterized by `` a barrage of spectacular special effects , a slew of fantastic monsters , a ferociously
funny villain -- and , most important , a refreshing lack of pretentiousness . '' Thomas lauded director Bryan Spicer for raising the quality of production
values for a feature film adaptation of the TV series while maintaining a likable `` comic - book look and sense of wonder '' and wholesome high school
characters parents would approve of . Caryn James of The New York Times thought that story-wise , it resembles multiple episodes of the television series
stringed together with slightly better special effects , and that the result was loud , headache - inducing and boring for adults but that children would enjoy
it . James further stated that too much of its running time is spent showing the Rangers without their powers . Roger Ebert gave it only half a star out of a
possible four stars , saying that it is `` as close as you can get to absolute nothing and still have a product to project on the screen , '' comparing it to
synthetic foods in brightly marketed packaging with no nutritional content .
</item 12>

<item 13>
The Divergent Series
. Retrieved 27 May 2014 . Jump up ^ `` Todd Lieberman Offers Updates on ALLEGIANT and Disney 's BEAUTY AND THE BEAST '' . Collider . Retrieved March 27 , 2015 .
Jump up ^ `` How to Audition for a Role on ' The Divergent : Allegiant Part 1 ′ '' . Retrieved March 27 , 2015 . Jump up ^ Zakarin , Jordan ( 11 April 2014 ) .
`` ' Divergent ' Finale ' Allegiant ' Will Be Split Into Two Movies '' . thewrap.com . Retrieved 11 April 2014 . Jump up ^ McNary , Dave ( December 17 , 2015 )
. `` ' Power Rangers , ' Final ' Divergent ' Movie 's Release Dates Moved Back '' . Variety . Retrieved December 19 , 2015 . ^ Jump up to : `` ' Divergent '
Finale to Skip Theaters , Launch as a TV Movie and Spinoff Series ( EXCLUSIVE ) '' . Variety . July 20 , 2016 .
</item 13>

<item 14>
Mighty Morphin Power Rangers: The Movie
For the 2017 film , see Power Rangers ( film ) . Mighty Morphin Power Rangers : The Movie Theatrical release poster Directed by Bryan Spicer Produced by Haim
Saban Shuki Levy Suzanne Todd Screenplay by Arne Olsen Story by John Kamps Arne Olsen Starring Karan Ashley Johnny Yong Bosch Steve Cardenas Jason David Frank
Amy Jo Johnson David Yost Jason Narvy Paul Schrier Paul Freeman Music by Graeme Revell Cinematography Paul Murphy Edited by Wayne Wahrman Production company
Saban Entertainment Toei Company Distributed by 20th Century Fox Release date June 30 , 1995 ( 1995 - 06 - 30 ) Running time 95 minutes Country United States
Language English Budget $15 million Box office $66.4 million Mighty Morphin Power Rangers : The Movie ( also known as Power Rangers : The Movie ) is a 1995
American superhero film based on the television series Mighty Morphin Power Rangers . It stars the ensemble cast of Karan Ashley , Johnny Yong Bosch , Steve
Cardenas , Jason David Frank , Amy Jo Johnson , and David Yost alongside the villains cast from the original series and Paul Freeman as Ivan Ooze .
</item 14>

<item 15>
Mighty Morphin Power Rangers: The Movie
Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and
destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the
path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the
Great Power to restore the Command Center and resurrect Zordon . In a mid-credits scene , Goldar briefly lounges in Zedd 's throne being served by Mordant only
to panic when Zedd and Rita appear having been released after Ivan was destroyed . Cast ( edit ) Karan Ashley as Aisha Campbell , The Yellow Ranger Johnny Yong
Bosch as Adam Park , The Black Ranger Steve Cardenas as Rocky DeSantos , The Red Ranger Jason David Frank as Tommy Oliver , The White Ranger Amy Jo Johnson as
Kimberly Hart , The Pink Ranger David Yost as Billy Cranston ,
</item 15>

<item 16>
Mighty Morphin Power Rangers: The Movie
Русский Suomi Svenska ไทย 7 more Edit links This page was last edited on 13 April 2018 , at 14 : 29 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 16>

<item 17>
Mighty Morphin Power Rangers: The Movie
Lord Zedd , Rita Repulsa , Goldar , and Mordant arrive at the construction site and crack open the egg , releasing Ivan Ooze after 6,000 years , a morphological
being who ruled Earth with an iron fist before he was overthrown by Zordon and a group of young warriors . Ivan lays siege to the Rangers ' Command Center and
incapacitates Zordon , robbing the Rangers of their powers . As the Rangers return to the Command Center , they find it destroyed and Zordon dying . Zordon 's
assistant Alpha 5 sends the Rangers to the distant planet Phaedos to obtain the Great Power and save Zordon . On the Moon , Ivan usurps Rita and Zedd , trapping
them in a snow globe , then sends his Tengu warriors to Phaedos and begins building an army . He uses children to bring his ooze to their parents , and it
hypnotizes them into becoming his workforce to dig up his Ecto - Morphicon Titans , twin war machines built during his reign .
</item 17>

<item 18>
Mighty Morphin Power Rangers: The Movie
wikipedia.org/w/index.php?title=Mighty_Morphin_Power_Rangers:_The_Movie&oldid=836236492 '' Categories : 1995 films English - language films 1990s action films
1990s martial arts films 1990s science fiction films 1990s superhero films 20th Century Fox films American films American fantasy adventure films American
children 's adventure films American children 's fantasy films American science fiction action films American superhero films Comets in fiction Directorial
debut films Films based on television series Films scored by Graeme Revell Films set in California Films shot in Queensland Films shot in Sydney Martial arts
science fiction films Mighty Morphin Power Rangers Ninja films Power Rangers films Saban Entertainment films Teen superhero films Mecha films Hidden categories
: Film articles using image size parameter Articles needing additional references from May 2015 All articles needing additional references Talk Contents About
Wikipedia Wikiquote Deutsch Ελληνικά Español Français 한국어 Italiano Bahasa Melayu Nederlands 日本 語 Polski Português Română Русский Suomi Svenska ไทย 7 more Edit
links This page
</item 18>

<item 19>
Mighty Morphin Power Rangers: The Movie
The film was then released separately on a single - sided DVD in 2003 . / Blu - ray The film was re-released with different packaging on DVD in 2011 . The film
was then re-released in 2017 in a bundled set with Turbo : A Power Rangers Movie ( this time as two single - sided DVD discs ) to coincide with the reboot film
Power Rangers . References ( edit ) Jump up ^ `` MIGHTY MORPHIN POWER RANGERS ( PG ) ( ! ) '' . British Board of Film Classification . 1995 - 07 - 11 .
Retrieved 2013 - 03 - 19 . ^ Jump up to : Mighty Morphin Power Rangers : The Movie at Box Office Mojo Jump up ^ Gritten , David ( 1995 - 06 - 28 ) . `` Oberon
to Ooze -- It 's All in a Day 's Work '' . The Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) .
</item 19>

<item 20>
Mighty Morphin Power Rangers: The Movie
( 2003 ) Dino Thunder ( 2004 ) S.P.D. ( 2005 ) Super Legends ( 2007 ) Legacy Wars ( 2017 ) Others `` Day of the Dumpster '' ( series premiere ) `` Go Go Power
Rangers '' ( theme song ) `` Power Rangers '' ( song ) A Rock Adventure World Tour Live on Stage Collectible Card Game Comics Mighty Morphin Justice League /
Power Rangers Home video Mighty Morphin Universe Rangers Planets Races Villains Zords Related articles Cast members Power / Rangers Super Sentai Power Rangers (
South Korea ) Power Rangers Dino Force Brave Corporate Haim Saban Saban Entertainment Saban Brands Shuki Levy Tony Oliver Disney Bandai Namco Entertainment
Bandai Hasbro Related Saban series VR Troopers Masked Rider Beetleborgs ( Big Bad & Metallix ) Ninja Turtles : The Next Mutation Mystic Knights of Tir Na Nog
Related DIC series Superhuman Samurai Syber - Squad Tattooed Teenage Alien Fighters from Beverly Hills Related Adness series Kamen Rider : Dragon Knight Films
directed by Bryan Spicer Mighty Morphin Power Rangers : The Movie ( 1995 ) McHale 's Navy ( 1997 ) For Richer or Poorer ( 1997 ) Retrieved from `` https://en.
</item 20>
=== END ITEM id=c1f8137d518700d1 ===

=== ITEM id=fd23935fe6df214d ===
Gold sentences and facts:
Sentence 0: Jean-François André Clervoy (born 19 November 1958) is a French engineer and a CNES and ESA astronaut.
  Fact 0.0: Jean-François André Clervoy was born on 19 November 1958.
  Fact 0.1: Jean-François André Clervoy is a French engineer.
  Fact 0.2: Jean-François André Clervoy is a CNES astronaut.
  Fact 0.3: Jean-François André Clervoy is an ESA astronaut.
Sentence 1: Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
  Fact 1.0: Prof. Dr. Ulrich Hans Walter was born on February 9, 1954.
  Fact 1.1: Prof. Dr. Ulrich Hans Walter is a German physicist.
  Fact 1.2: Prof. Dr. Ulrich Hans Walter is a German engineer.
  Fact 1.3: Prof. Dr. Ulrich Hans Walter is a former DFVLR astronaut.

Retrieved items:
<item 1>
Man Will Conquer Space Soon!
Man Will Conquer Space Soon!

 was the title of a famous series of 1950s magazine articles in "Collier's" detailing Wernher von Braun's plans for manned spaceflight.

 Edited by Cornelius Ryan, the individual articles were authored by such space notables of the time as Willy Ley, Fred Lawrence Whipple, Dr. Joseph Kaplan, Dr.
Heinz Haber, and von Braun.

 The articles were illustrated with paintings and drawings by Chesley Bonestell, Fred Freeman, and Rolf Klep, some of the finest magazine illustrators of the
time.
</item 1>

<item 2>
Patrick Baudry
Patrick Pierre Roger Baudry (born March 6, 1946 in Cameroon), is a retired Lieutenant Colonel in the French Air Force and a former CNES astronaut.

 In 1985, he became the second French citizen in space, after Jean-Loup Chrétien, when he flew aboard NASA's Space Shuttle mission STS-51-G.
</item 2>

<item 3>
Otto Struve
Otto Struve (August 12, 1897 – April 6, 1963) was a astronomer.

 In Russian, his name is sometimes given as Otto Lyudvigovich Struve (Отто Людвигович Струве); however, he spent most of his life and his entire scientific
career in the United States.

 Otto was the descendant of famous astronomers of the Struve family; he was the son of Ludwig Struve, grandson of Otto Wilhelm von Struve and great-grandson of
Friedrich Georg Wilhelm von Struve.

 He was also the nephew of Karl Hermann Struve.
</item 3>

<item 4>
Ernst Messerschmid
Prof. Dr. Ernst Willi Messerschmid (born May 21, 1945) is a German physicist and former astronaut.
</item 4>

<item 5>
Christer Fuglesang
Arne Christer Fuglesang (] ) (born March 18, 1957 in Stockholm) is a Swedish physicist and an ESA astronaut.

 He was first launched aboard the STS-116 Space Shuttle mission on December 10, 2006, at 01:47 GMT, making him the first Swedish citizen in space.
</item 5>

<item 6>
Bertalan Farkas
Bertalan Farkas (born August 2, 1949) is the first Hungarian cosmonaut and the first Esperantist in space.

 He is currently the president of Airlines Service and Trade.

 With Charles Simonyi's travel, Farkas is no longer the only Hungarian who has been to space (he is still the only astronaut, as Simonyi flew as a space
tourist).
</item 6>

<item 7>
Jean-François Clervoy
Jean-François André Clervoy (born 19 November 1958) is a French engineer and a CNES and ESA astronaut.

 He is a veteran of three NASA Space Shuttle missions.
</item 7>

<item 8>
Claude Nicollier
Claude Nicollier (born 2 September 1944 in Vevey, Switzerland) is the first astronaut from Switzerland.

 He has flown on four Space Shuttle missions.

 His first spaceflight (STS-46) was in 1992, and his final spaceflight (STS-103) was in 1999.

 He took part in two servicing missions to the Hubble Space Telescope (called STS-61 and STS-103).

 During his final spaceflight he participated in a spacewalk, becoming the first European Space Agency astronaut to do so during a Space Shuttle mission
(previous ESA astronauts conducted spacewalks aboard "Mir", see List of spacewalks and moonwalks 1965–1999).

 In 2000 he was assigned to the Astronaut Office Extravehicular Activity Branch, while maintaining a position as Lead ESA Astronaut in Houston.

 Nicollier retired from ESA in April 2007.
</item 8>

<item 9>
Jean-Loup Puget
Jean-Loup Puget (born 7 March 1947) is a French astrophysicist.

 His current research interests lie in the Cosmic Microwave Background.

 Jean-Loup Puget and his collaborators reported the first identification of the Cosmic infrared background using COBE data.

 He is also, along with Alain Léger, credited with the origin of the hypothesis that the series of infrared lines observed in numerous astrophysical objects are
caused by emission from polycyclic aromatic hydrocarbons.

 He is currently principal investigator of the HFI module of the Planck space mission.
</item 9>

<item 10>
Al Ulmer
Alfred C. Ulmer, Jr. was born in Jacksonville, Florida in August 1916.

 He was of Swiss extraction on his father's side, his father having been born in Zurich.

 Ulmer graduated from Princeton University in 1939 and joined the United States Navy prior to the start of World War II, ultimately becoming a major head of
intelligence operations during World War II.

 He married Doris Gibson Bridges and had three sons (Alfred III, James and Nicolas) and a daughter (Marguerite).

 He received the Intelligence Medal of Merit when he retired from his position in 1962.

 Ulmer then went on to business and in the 1980s joined the Swiss banking firm Lombard Odier et Cie. in Geneva, later setting up Lombard Odier's operations in
Bermuda.

 He died on June 22, 2000 in Virginia Beach, Virginia.
</item 10>

<item 11>
Eberhard Köllner
Eberhard Köllner (born 29 September 1939 in Stassfurt, Germany) was selected for Soyuz 31 as the backup for Sigmund Jähn.
</item 11>

<item 12>
Sigmund Jähn
Sigmund Werner Paul Jähn (born 13 February 1937) is a German cosmonaut and pilot, who in 1978 became the first East German (and German native) to fly in space
as part of the Soviet Union's Interkosmos programme.
</item 12>

<item 13>
Walter Cunningham
Ronnie Walter Cunningham (born March 16, 1932), (Col, USMCR, Ret.)

, better known as Walter Cunningham, is a retired American astronaut.

 In 1968, he was a Lunar Module Pilot on the Apollo 7 mission.

 He was NASA's third civilian astronaut (after Neil Armstrong and Elliot See), and has also been a fighter pilot, physicist, entrepreneur, venture capitalist,
author of "The All-American Boys", lecturer, and host of the radio show "Lift-off to Logic".

 Walter Cunningham attended UCLA.
</item 13>

<item 14>
Philippe Perrin
Philippe Perrin (Colonel, French Air Force) (born January 6, 1963) is a French test pilot and former CNES and European Space Agency astronaut.
</item 14>

<item 15>
Walter Dornberger
Major-General Dr. Walter Robert Dornberger (6 September 1895 – 27 June 1980) was a German Army artillery officer whose career spanned World War I and World War
II.

 He was a leader of Nazi Germany's V-2 rocket program and other projects at the Peenemünde Army Research Center.
</item 15>

<item 16>
Ulf Merbold
Dr. Ulf Dietrich Merbold (born June 20, 1941) is the first West German citizen and second German native (after Sigmund Jähn) to have flown in space.

 He is also the first member of the European Space Agency Astronaut Corps to participate in a spaceflight mission and the first non-US citizen to reach orbit in
a US spacecraft.

 In 1983, he and Byron Lichtenberg became the first Payload Specialists to fly on the shuttle.
</item 16>

<item 17>
Ulrich Walter
Prof. Dr. Ulrich Hans Walter (born February 9, 1954) is a German physicist/engineer and a former DFVLR astronaut.
</item 17>

<item 18>
Hans Schlegel
Hans Wilhelm Schlegel (Überlingen, 3 August 1951) is a German physicist, an ESA astronaut, and a veteran of two NASA Space Shuttle missions.
</item 18>

<item 19>
Samantha Cristoforetti
Samantha Cristoforetti (] ; born 26 April 1977 in Milan) is an Italian European Space Agency astronaut, Italian Air Force pilot and engineer.

 She holds the record for the longest uninterrupted spaceflight of a European astronaut (199 days, 16 hours), and until June 2017 held the record for the
longest single space flight by a woman until this was broken by Peggy Whitson.

 She is also the first Italian woman in space.

 Samantha Cristoforetti is also known as the first person who brewed an espresso coffee in space.
</item 19>

<item 20>
Jean-Loup Chrétien
Jean-Loup Jacques Marie Chrétien (born 20 August 1938) is a French retired "Général de Brigade" (brigadier general) in the "Armée de l'Air" (French air force),
and a former CNES spationaut.

 He flew on two Franco-Soviet space missions and a NASA Space Shuttle mission.

 Chrétien was the first Frenchman and the first western European in space.
</item 20>
=== END ITEM id=fd23935fe6df214d ===

=== ITEM id=d9d76fefe0744ead ===
Gold sentences and facts:
Sentence 0: Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.
  Fact 0.0: Saddle Rock Elementary School is also called Saddle Rock.
  Fact 0.1: Saddle Rock Elementary School is an elementary school.
  Fact 0.2: Saddle Rock Elementary School comprises grades Kindergarten through 5.
Sentence 1:  It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.
  Fact 1.0: Saddle Rock Elementary School is a public school.
  Fact 1.1: Saddle Rock Elementary School is located in Great Neck, New York, USA.
  Fact 1.2: Saddle Rock Elementary School is part of the Great Neck School District.
Sentence 2: The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.
  Fact 2.0: The Great Neck School District is a comprehensive community public school district.
  Fact 2.1: The Great Neck School District primarily serves students in Great Neck, New York.
Sentence 3:  It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
  Fact 3.0: The Great Neck School District is Union Free School District Number 7.
  Fact 3.1: The Great Neck School District is in the Town of North Hempstead.
  Fact 3.2: The Great Neck School District is in Nassau County, New York, United States.
  Fact 3.3: The Great Neck School District is on Long Island.

Retrieved items:
<item 1>
Floral Park, New York
Floral Park is an incorporated village in Nassau County, New York, United States, on Long Island.

 The neighborhood of Floral Park in the New York City borough of Queens, is adjacent to the village.

 The village is at the western border of Nassau County, and is located mainly in the Town of Hempstead, while the section north of Jericho Turnpike is within
the Town of North Hempstead.

 The population as of the US Census of 2010 is 15,863.
</item 1>

<item 2>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 2>

<item 3>
New Jersey Japanese School
The New Jersey Japanese School (ニュージャージー日本人学校 , "Nyūjājī Nihonjin Gakkō" , NJJS) is a Japanese school located in Oakland, New Jersey, United States in the New
York City metropolitan area.

 It is one of the two Japanese day schools operated by the Japanese Educational Institute of New York (JEI; ニューヨーク日本人教育審議会 "Nyūyōku Nihonjin Kyōiku Shingi
Kai"), a nonprofit organization which also operates two Japanese weekend school systems in the New York City area.
</item 3>

<item 4>
North Boone Community Unit School District 200
The current principal is Matt Klett.

 All students who graduate from one of the district elementary schools will consolidate at the fifth grade in one school, called North Boone Upper Elementary
School, whose principal is Mike Greenlee;all students move on to North Boone Middle School, headed by Jeremiah Auble, which educates those in grades seven and
eight.

 The last leg of education this district can provide is to those from grade nine to grade twelve; the facility is called North Boone High School, whose
principal is named Jacob Hubert.

 The current superintendent is Steven Baule.

 The mascot of the district high school is the Viking.
</item 4>

<item 5>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 5>

<item 6>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 6>

<item 7>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 7>

<item 8>
Saddle Rock Elementary School
Saddle Rock Elementary School or simply "Saddle Rock" is an elementary school, comprising grades Kindergarten through 5.

 It is a public school located in Great Neck, New York, USA as part of the Great Neck School District.

 The school has been recognized by the Blue Ribbon Schools Program.
</item 8>

<item 9>
Cayuga Secondary School
Cayuga Secondary School is a secondary school located at 70 Highway 54, Cayuga, Ontario, Canada.

 It is part of the Grand Erie District School Board.

 Cayuga Secondary School opened in 1963 under the name Cayuga Technical and Commercial High School since it did not offer a grade 13 program.

 It earned secondary school status in 1970.

 The students come from J. L. Mitchener, Rainham Central, Seneca Central Seneca Unity and Oneida Central public schools, Caledonia as well as some students from
the Six Nations Reserve and from the Catholic elementary school St. Stephen's.

 The school currently has about 600 students enrolled.

 It is the home of the Warriors Football Team, The team has currently joined "Forces" With one of its two rivals(Hagersville/McKinnon) Hagersville.

 After a previous coach left after the 2015 season the two schools contacted one another and became the "Warricanes"
</item 9>

<item 10>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 10>

<item 11>
St. Mary's High School (Manhasset, New York)
Saint Mary's High School is a private Catholic high school in Manhasset, New York.

 St. Mary's parish is part of the Roman Catholic Diocese of Rockville Centre yet the High School serves families of the Roman Catholic Archdiocese of New York,
the Diocese of Brooklyn and the Diocese of Rockville Centre.

 It is located off Northern Boulevard at 51 Clapham Avenue, Manhasset, near the Miracle Mile.

 St. Mary's Men's Varsity Ice Hockey is the all-time leader in State Championships.
</item 11>

<item 12>
Lanesborough School
Lanesborough School is an independent, preparatory school in Guildford, Surrey.

 The school was established in 1930 and acts as the choir school for Guildford Cathedral.

 Lanesborough is an important feeder school for RGS Guildford.
</item 12>

<item 13>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 13>

<item 14>
Burbank School District 111
Burbank School District 111 is an elementary school district located in Burbank, a Chicago suburb just south of Chicago Midway International Airport in Cook
County, Illinois.

 There are seven elementary schools in District 111.

 They are all kindergarten through sixth grade and located within the city of Burbank.

 The elementary schools are: Luther Burbank Elementary School under direction of principal Robert Mocek, principal Marian Stockhausen's Richard Byrd Elementary
School, Jacqueline Kennedy Elementary School under direction of principal Charles Roza, principal Mark Antkiewicz's Rosa Maddock Elementary School, principal
Patricia Donaghue's Frances McCord Elementary School, principal Mary Anne Sheehan's Edward J. Tobin Elementary School, which was reopened in 2007 after being
rebuilt, and principal Mary Rein's Harry Fry Elementary School, which closed after the 2003-2004 school year and reopened during the 2009-2010 school year.

 Graduates from all these elementary schools move on to Liberty Junior High School, which is under direction of principal Jim Martin.

 The district superintendent is Carol Kunst.
</item 14>

<item 15>
Monmouth Heights at Marlboro, New Jersey
Monmouth Heights at Marlboro is an unincorporated community located within Marlboro Township in Monmouth County, New Jersey, United States.

 The housing development was created in the 1960s by Levitt & Sons though some protests occurred by long-time residents of Marlboro Township at the time of its
creation.

 The community is located along New Jersey Route 79 across the highway from Marlboro High School.
</item 15>

<item 16>
Great Neck, NY, encompasses nine North Hempstead villages/hamlets (~40,000 residents), five ZIP codes and one school district; Saddle Rock is its Blue Ribbon
K–5 school. Floral Park village had 15,863 residents in 2010. Old Country Road serves central Nassau shopping and partly borders Hempstead/North Hempstead. Long
Island’s 75-mile outer barrier separates lagoons from the Atlantic. The Nassau Herald serves Five Towns. Other entries describe
</item 16>

<item 17>
Great Neck School District
The Great Neck School District is a comprehensive community public school district primarily serving students in Great Neck, New York.

 It also serves students in some parts of Manhasset and New Hyde Park.

 It is Union Free School District Number 7 in the Town of North Hempstead, Nassau County, New York, United States, on Long Island.
</item 17>

<item 18>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 18>

<item 19>
East Lyme High School
East Lyme High School is a high school located in the Flanders Village region of East Lyme, Connecticut.

 It is operated by East Lyme Public Schools.

 The mascot is Sven the Viking.

 Students from the town of Salem, Connecticut in grades 9 through 12 attend high school in East Lyme (as they have no high school of their own); this will be
the case until at least 2016 when the current co-op agreement between the two towns expires.
</item 19>

<item 20>
Village School (Great Neck, New York)
Village School (also known as VS) is an American long-established public alternative school.

 It is a member of Coalition of Essential Schools and is located in the village of Great Neck, New York, serving students in grades 8 through 12.

 Village School is one of three high schools in the Great Neck School District, which includes Great Neck North High School and Great Neck South High School.

 Village School offers its 39 students an outdoor education program, college preparatory program, and inclusion of students with disabilities.
</item 20>
=== END ITEM id=d9d76fefe0744ead ===

=== ITEM id=16ff696a9fc67125 ===
Gold sentences and facts:
Sentence 0: St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.
  Fact 0.0: St. Elizabeths Hospital opened in 1855.
  Fact 0.1: St. Elizabeths Hospital opened as the first federally operated psychiatric hospital in the United States.
Sentence 1:  Founded in 1861, it is the longest continuously operating hospital in the District.
  Fact 1.0: St. Elizabeths Hospital was founded in 1861.
  Fact 1.1: St. Elizabeths Hospital is the longest continuously operating hospital in the District.

Retrieved items:
<item 1>
Vassar Brothers Medical Center
Vassar Brother Medical Center (locally known as Vassar Hospital or VBMC) is a major medical facility located in the city of Poughkeepsie, New York that is a
member of the Health Quest network, a nonprofit family of hospitals and healthcare centers in the Hudson Valley area.

 VBMC is one of two major medical centers located in Dutchess County, New York, the other being Mid-Hudson Regional Hospital of Westchester Medical Center.

 The hospital was first incorporated in 1882 under the name Vassar Brothers Hospital, following contributions made by John Guy Vassar following the death of his
brother.

 The hospital opened its doors in 1887, and initially had 40 beds divided up into four wards, each containing ten beds.

 At the time the hospital opened it also contained a labor and delivery ward, a children's ward, a nursery, three private rooms, and two isolation rooms.

 Several major renovations occurred in 1983, 1991, and 2001; adding critical care areas, a new operating and delivery wing, and a cancer care center,
respectively.
</item 1>

<item 2>
Winfred Overholser
Winfred Overholser (1892 – October 6, 1964) was an American psychiatrist, president of the American Psychiatric Association, and for 25 years the superintendent
of St. Elizabeths Hospital, a federal institution for the mentally ill in Washington, D.C.
</item 2>

<item 3>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 3>

<item 4>
Vassar Brothers Medical Center
In 2002 Vassar Brothers Hospital officially became Vassar Brothers Medical Center.

 In September 2016, VBMC announced a new $500 million expansion which would almost double the number of available rooms.

 Construction on the expansion is expected to be completed in 2019.
</item 4>

<item 5>
Loreta Janeta Velázquez
Loreta Janeta Velázquez (June 26, 1842 – 1923), was a Cuban-born woman who masqueraded as a male Confederate soldier during the American Civil War.

 After her soldier husband's accidental death, she enlisted in the Confederate States Army in 1861.

 She then fought at Bull Run, Ball's Bluff, and Fort Donelson, but was discharged when her gender was discovered while in New Orleans.

 Undeterred, she reenlisted and fought at Shiloh, until unmasked once more.

 She then became a Confederate spy, working in both male and female guises, and as a double agent also reporting to the U.S. Secret Service.

 She remarried three more times, being widowed in each instance.

 According to William C Davis, she died in January 1923 under the name Loretta J. Beard after many years away from the public eye in a public psychiatric
facility, St. Elizabeths Hospital.

 She spied on the Union for about 5 years.
</item 5>

<item 6>
Joseph R. Anderson
Joseph Reid Anderson (February 16, 1813 – September 7, 1892) was an American civil engineer, industrialist, and soldier.

 During the American Civil War he served as a Confederate general, and his Tredegar Iron Company was a major source of munitions and ordnance for the
Confederate States Army.

 Starting with a small forge and rolling mill in the mid-1830s, It was a flourishing operation by 1843 when he leased it.

 He eventually bought the company outright in 1848 and forcefully and aggressively built Tredegar Iron Works into the South's largest and most significant iron
works.

 When the Civil War broke out he entered the Army as a Brigadier General in 1861.

 Shortly after he was wounded and then resigned from the Army returning to the iron works.

 It was the Confederacy's major (and for much of the war only) source of cannons and munitions, employing some 900 workers, most of whom slaves.

 His plant was confiscated by the United States In 1865, but returned to him in 1867 and he remained president until his death.

 Anderson was very active in local civic and political affairs.
</item 6>

<item 7>
Compromise of 1790
The Compromise of 1790 was a compromise between Alexander Hamilton on the one hand and Thomas Jefferson and James Madison whereby Hamilton won the decision for
the national government to take over and pay the state debts, while Jefferson and Madison obtained the national capital (District of Columbia) for the South.

 The compromise resolved the deadlock in Congress.

 Southerners were blocking the assumption of state debts by the treasury, thereby destroying the Hamiltonian program for building a fiscally strong nation
state.

 Northerners rejected the proposal, much desired by Virginians, to locate the permanent national capital on the Virginia-Maryland border.

 The compromise made possible the passage of the Residence and Funding (Assumption) Acts in July and August 1790.

 Historian Jacob Cooke says it is, "generally regarded as one of the most important bargains in American history, ranking just below the better known Missouri
Compromise and the Compromise of 1850."
</item 7>

<item 8>
Old Church of St George, Hill Street Dublin
The Old Church of St. George, commonly called "Little George's" in Hill Street (formerly Temple Street Lower) Parish of St. Mary, Dublin was built in 1668 by
the Eccles family for their workmen and also as a chapel-of-ease to the nearby St. Mary's Church.

 However, that St. Mary's Church was not St. Mary's Church, Dublin as its foundation stone was laid in 1700, and it was not St. Mary's Abbey, Dublin as it was
dissolved in 1539.

 Therefore St George's church, Hill Street, may have been a Chapel-of-Ease to St. Michan's Church in Church Street.

 The main body of the church, with the exception of the tower, was demolished in 1894.
</item 8>

<item 9>
Heritage Hospital
Heritage Hospital is a hospital located in Tarboro, North Carolina.

 It is a part of the University Health Systems of Eastern Carolina (UHSEC).

 Edgecombe General Hospital opened as a county-owned hospital in 1916.

 It succeeded Pittman Hospital, which opened in 1901.

 In 1959, the Hill-Burton Act helped combine Edgecombe General Hospital, with three other facilities.

 Edgecombe County sold the hospital to Hospital Corporation of America (HCA) in 1982.

 HCA opened a 127-bed facility in 1985, named Heritage Hospital.

 UHSEC bought Heritage Hospital in 1998 from HCA.

 The hospitals focus is as a community hospital.

 The hospital has 101 general and 16 rehabilitation hospital beds.

 It has five Shared Inpatient/Ambulatory Surgery, two Endoscopy, and one C-Section operating rooms.
</item 9>

<item 10>
St. Mary's Church (Swormville, New York)
St. Mary's Catholic Church is a church located on the corner of Transit (New York State Route 78) and Stahley roads in Swormville, New York, in the United
States.

 Originally known as St. Mary’s Church of the Assumption at Transit, the building was constructed of about 260,000 bricks.

 John Nepomucene Neumann (later to be named St. John Neumann) started to visit Swormville, celebrating mass in local homes, barns and fields.

 In 1839 he instructed that a small house would be made to hold mass.

 Bishop John Timon established the first catholic church (St. Mary's) of the town of Clarence, New York.

 In 1861, Father Michael Schinabeak made plans for a church to be constructed.

 Construction began in 1862 and finished in fall of 1865.

 The official opening of the Church was in January 1866.

 In 2010 a new Church was constructed behind the old St. Mary's.
</item 10>

<item 11>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 11>

<item 12>
St Anne Within the Liberty of Westminster
St Anne Within the Liberty of Westminster, also known as St Anne Soho, was a civil parish in the metropolitan area of London, England.

 The creation of the parish accompanied the building of St Anne's Church, Soho to meet the demands of the growing population.

 The parish was formed in 1687 from part of the ancient parish of St Martin in the Fields in the Liberty of Westminster and county of Middlesex.

 It included the eastern section of the contemporary districts of Soho to the north of Shaftesbury Avenue and Chinatown to the south of it.

 Initially controlled by a select vestry, the parish was governed by an open vestry of all inhabitants until 1855, when the vestry was superseded for most
purposes by the Strand District Board of Works.

 In 1889 the parish became part of the County of London and in 1900 the local authority became Westminster City Council.

 The parish continued to have nominal existence until 1922.
</item 12>

<item 13>
Providence Hospital (Washington, D.C.)
Providence Hospital is a 408 bed hospital located in the District of Columbia.

 Founded in 1861, it is the longest continuously operating hospital in the District.

 Providence Hospital is a member of Ascension Health, the largest non-profit health care organization in the United States.
</item 13>

<item 14>
Douglass (Washington, D.C.)
Douglass is a residential neighborhood in Southeast Washington, D.C., on the eastern side of St. Elizabeths Hospital, on the border of the Congress Heights
Metro Station.

 It is bounded by Suitland Parkway to the north and east, Alabama Avenue to the south, and the St. Elizabeths campus to the west.
</item 14>

<item 15>
Royal Canadian Artillery Museum
The Royal Canadian Artillery Museum, Canada’s National Artillery Museum, is a museum dedicated to telling the complete story of the more than 200,000 Canadian
Gunners who have served Canada in war and peace since 1855.

 The museum is Canada’s National Artillery Museum, a Manitoba Star Attraction and one of the largest military museums in Canada.The Royal Regiment of Canadian
Artillery (RCA) has been a part of the fabric of Canadian history since the earliest days of our nation.

 In 1962, the RCA Museum was established at Canadian Forces Base Shilo in order to preserve and interpret this proud heritage for future generations.
</item 15>

<item 16>
Congress Heights station
Congress Heights is an island platformed Washington Metro station in the Congress Heights neighborhood of Washington, D.C., United States.

 The station was opened on January 13, 2001, and is operated by the Washington Metropolitan Area Transit Authority (WMATA).

 Providing service for only the Green Line, the station is located at Alabama Avenue and 13th Street, lying under St. Elizabeths Hospital.

 Congress Heights is the last Green Line station in the District of Columbia going southeast.
</item 16>

<item 17>
Montefiore New Rochelle Hospital
Montefiore New Rochelle Hospital (formerly Sound Shore Medical Center) is a community-based, teaching hospital located at 16 Guion Place in the city of New
Rochelle, in Westchester County, New York, and affiliated with the Albert Einstein College of Medicine.

 The hospital opened in 1892 as New Rochelle Hospital.

 On November 6, 2013, Sound Shore was acquired by the Bronx-based Montefiore Medical Center, the University Hospital for the Albert Einstein College of
Medicine, was renamed Montefiore New Rochelle Hospital, and became part of the Montefiore Health System.
</item 17>

<item 18>
St. Elizabeths Hospital
St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.

 Housing over 8,000 patients at its peak in the 1950s, the hospital at one point had a fully functioning medical-surgical unit, a school of nursing, and
accredited internships and psychiatric residencies.

 Its campus was designated a National Historic Landmark in 1990.
</item 18>

<item 19>
History of psychiatric hospitals in Pittsburgh
Pittsburgh, Pennsylvania, United States, is home to a plethora of hospitals, be it for the physically ill or, what was defined as the insane and feeble minded.

 In 1891, the St. Margaret Memorial Hospital opened under John H. Shoenberger.

 In 1908, the Pittsburgh Hospital was run under C. A. Fagan, and on June 1, 1889, the South Side Hospital opened under Anna M. Rindlaub.

 Pittsburgh, commonly known as the "Steel City," also built up a reputation for its abundance of hospitals that had opened up within a fairly close time period
of each other.

 During this time, many new mental hospitals were established due to overcrowding.

 In 1899, a building to house the mentally insane, Mayview State Hospital, was constructed; but it was not long before the complex had a reputation “as a place
of sorrow” due to the lack of proper health care patients received during their stay.
</item 19>

<item 20>
St. John's Regional Medical Center (California)
St. John's Regional Medical Center is a hospital located in Oxnard, California in the United States, and is operated by Dignity Health, along with its sister
hospital, St. John's Pleasant Valley Hospital in Camarillo, California.

 The hospital was founded in 1912.

 St. John's Regional Medical Center and St. John's Pleasant Valley Hospital offer comprehensive medical services, including 24-hour emergency medical and
surgical services and care, cancer and oncology care and support, cardiovascular care, community outreach and screenings, diagnostic imaging services,
laboratory services, maternity and women's services, neonatal intensive care, palliative care, patient and family education, rehabilitation services, spine and
orthopedic care, weight loss surgery, wound healing and oxygen therapy, and more.

 Together, St. John's Regional Medical Center and St. John's Pleasant Valley Hospital represent the largest acute-care health organization in Ventura County.

 St. John's hospitals serve all of Ventura County and beyond, including the cities of Camarillo, Moorpark, Oxnard, Port Hueneme, Ventura, and Somis.
</item 20>
=== END ITEM id=16ff696a9fc67125 ===
