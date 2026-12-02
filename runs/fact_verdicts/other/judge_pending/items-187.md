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

=== ITEM id=17c83601a41522c8 ===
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
Offshore Festival
The Offshore Festival was a camp-out rock and alternative music festival held during Easter at a farm near Torquay, Victoria, Australia from the late 1990s to
2001.

 It was run by the same organisers as the Falls Festival, held at nearby Lorne on New Year's Eve.

 It interlinked with the Rip Curl Pro surfing event, held at nearby Bells Beach, and festival ticketholders had free admission to the surfing event.
</item 1>

<item 2>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 2>

<item 3>
Electoral district of Broken Hill
Broken Hill was an electoral district of the Legislative Assembly in the Australian state of New South Wales.

 From 1894 to 1913, the Broken Hill district was covered by the electoral districts of "Broken Hill", Willyama and Sturt.

 In the 1912 redistribution, the electoral district of "Broken Hill" was abolished and absorbed into "Willyama" and "Sturt".

 In 1920, "Willyama", "Sturt" and the electoral district of Cobar were combined to create a three-member "Sturt".

 In 1927, single-member electorates were recreated and the city of Broken Hill was split between "Sturt" and Murray.

 From 1932, the city of Broken Hill was split between "Sturt" and Cobar.

 In 1968 "Sturt" was renamed Broken Hill and included all of the city of Broken Hill.

 In 1999, it was merged with part of "Murray" and renamed the electoral district of Murray-Darling.
</item 3>

<item 4>
Pakenham, Victoria
Pakenham is a satellite suburb of Melbourne on the edge of the West Gippsland region of Victoria, Australia, 56 km south-east of Melbourne's Central Business
District, located within the Shire of Cardinia local government area.

 Pakenham recorded a population of 46,421 at the 2016 Census.
</item 4>

<item 5>
Beaconsfield, Victoria
Beaconsfield is a satellite suburb of Melbourne, Victoria, Australia, 46 km south-east of Melbourne's Central Business District, located within the Shire of
Cardinia local government area.

 Beaconsfield recorded a population of 6,714 at the 2016 Census.
</item 5>

<item 6>
Electoral district of Braidwood
Braidwood was an electoral district of the Legislative Assembly in the Australian state of New South Wales between 1859 and 1904, which included the town of
Braidwood.

 It replaced parts of the electoral district of United Counties of Murray and St Vincent and the electoral district of Southern Boroughs.

 In 1904 it was largely absorbed into the electoral district of Queanbeyan.
</item 6>

<item 7>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 7>

<item 8>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 8>

<item 9>
Mulga Island
Mulga Island is a small island 3 nmi off the coast and 5 nmi northeast of Kirkby Head, Enderby Land in Antarctica.

 Plotted from air photos taken from ANARE (Australian National Antarctic Research Expeditions) aircraft in 1956.

 Mulga is the vernacular name for species of Acacia found in semi-desert areas of Australia.
</item 9>

<item 10>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 10>

<item 11>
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
</item 11>

<item 12>
John Hatton (politician)
John Edward Hatton AO (born 29 May 1933) is former Australian politician, and a National Trust of Australia nominated Australian Living Treasure.

 He was the independent member of the Legislative Assembly of the New South Wales parliament for the seat of South Coast from 1973 to 1995.

 Notably, the allegations about police corruption Hatton raised in Parliament resulted in the Wood Royal Commission.

 He is currently a social activist in his local community.
</item 12>

<item 13>
Electoral district of Nunawading
The electoral district of Nunawading was an electoral district of the Legislative Assembly in the Australian state of Victoria, located in the eastern Melbourne
suburb of Nunawading.

 A notable former member was future Prime Minister, Robert Menzies.
</item 13>

<item 14>
Electoral district of Tullamarine
Electoral district of Tullamarine was an electoral district of the Legislative Assembly in the Australian state of Victoria.

 The district centred on the suburb of Tullamarine, about 17km north-west of Melbourne.
</item 14>

<item 15>
Electoral district of Emerald Hill
Emerald Hill was an electoral district of the Victorian Legislative Assembly, Australia.

 It covered part of the inner-city suburb South Melbourne and consisted part of the previous Electoral district of South Melbourne which was abolished in 1859.

 (The other part of the South Melbourne electorate became the Electoral district of Sandridge).
</item 15>

<item 16>
Electoral district of North Eastern Boroughs
North Eastern Boroughs was an electoral district of the Legislative Assembly in the Australian state of New South Wales from 1856 to 1859 that included the
towns of Newcastle, Stockton and Raymond Terrace.

 It was partly replaced by the electoral district of Newcastle and the electoral district of Hunter.
</item 16>

<item 17>
Spencer Park, Queensland
Spencer Park (currently known as Corporate Travel Management Stadium) is a football stadium located in the suburb of Newmarket, north of Brisbane, Queensland,
Australia.

 It is home to National Premier Leagues Queensland team Brisbane City FC.

 The stadium, while officially holding 10,000, seats only 3,000 under the grandstand, the "Gino Merlo Stand".

 The stadium opened in 1963 on the site of an old Brisbane City Council waste disposal site, and underwent a major renovation in 1981 with the construction of
the Gino Merlo Stand.

 The stadium is home to La Rustica restaurant, where traditional Italian foods, including pizza, are served.
</item 17>

<item 18>
Low Transit Industries
Low Transit Industries was an independent record label founded in Melbourne, Australia in 1999 by Darren Smallman (BATTLE WORLDWIDE) and Simon Baird.

 The label toured and released bands across the world until 2010 when the partners closed operations due to Darren Smallman moving to the UK where he now runs
BATTLE WORLDWIDE which is a record label, book publisher, music publisher and PR services company.
</item 18>

<item 19>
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
</item 19>

<item 20>
Officer, Victoria
Officer is a satellite suburb of Melbourne, Victoria, Australia, 54 km south-east of Melbourne's Central Business District, located within the Shire of Cardinia
local government area.

 Officer recorded a population of 7,133 at the 2016 Census.
</item 20>
=== END ITEM id=17c83601a41522c8 ===

=== ITEM id=067682b03a7ca64c ===
Gold sentences and facts:
Sentence 0: Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother . Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New '' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti .
  Fact 0.0: Tracy McConnell is better known as 'The Mother'.
  Fact 0.1: Tracy McConnell is the title character from the CBS television sitcom How I Met Your Mother.
  Fact 0.2: The sitcom is narrated by Future Ted.
  Fact 0.3: The sitcom tells the story of how Ted Mosby met The Mother.
  Fact 0.4: Tracy McConnell appears in 8 episodes.
  Fact 0.5: Tracy McConnell's episodes run from 'Lucky Penny' to 'The Time Travelers'.
  Fact 0.6: Tracy McConnell appears as an unseen character in those episodes.
  Fact 0.7: Tracy McConnell was first seen fully in 'Something New'.
  Fact 0.8: Tracy McConnell was promoted to a main character in season 9.
  Fact 0.9: The Mother is played by Cristin Milioti.

Retrieved items:
<item 1>
The Mother (How I Met Your Mother)
https://twitter.com/CarterBays/status/452299544995184640 Jump up ^ James , Lauren ( April 5 , 2014 ) . `` ' How I Met Your Mother ' May Get Alternate Ending
After Petition , Says Carter Bays '' . Contact Music . Retrieved July 7 , 2014 . Jump up ^ Kreps , Daniel ( September 6 , 2014 ) . `` Watch the Happier ' How I
Met Your Mother ' Alternate Ending '' . Rolling Stone . Retrieved November 16 , 2014 .
</item 1>

<item 2>
The Mother (How I Met Your Mother)
Tracy McConnell appears in 8 episodes from `` Lucky Penny '' to `` The Time Travelers '' as an unseen character ; she was first seen fully in `` Something New
'' and was promoted to a main character in season 9 . The Mother is played by Cristin Milioti . The story of how Ted met The Mother is the framing device behind
the series ; many facts about her are revealed throughout the series , including the fact that Ted once unwittingly owned her umbrella before accidentally
leaving it behind in her apartment . Ted and The Mother meet at the Farhampton train station following Barney Stinson and Robin Scherbatsky 's wedding ; this
scene is shown in `` Last Forever '' , the series finale . The Mother 's death from an unspecified terminal illness in 2024 , also revealed in the series finale
, received a mixed reaction from fans . An alternate ending was released in the ninth season DVD . In the alternate ending , Tracy Mosby is still living when
Ted is telling the story in 2030 .
</item 2>

<item 3>
The Mother (How I Met Your Mother)
Rolling Stone . Retrieved November 16 , 2014 . ( hide ) How I Met Your Mother Episodes Season 1 Season 2 Season 3 Season 4 Season 5 Season 6 Season 7 Season 8
Season 9 Characters Ted Mosby Marshall Eriksen Lily Aldrin Barney Stinson Robin Scherbatsky The Mother ( Tracy McConnell ) Soundtracks How I Met Your Music
Related articles Awards and nominations The Bro Code Cheerleader effect `` Nothing Suits Me Like a Suit '' Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Mother_(How_I_Met_Your_Mother)&oldid=802354471 '' Categories : How I Met Your Mother characters Fictional
characters introduced in 2013 Fictional female musicians Hidden categories : Pages using deprecated image syntax Pages using infobox character with unknown
parameters Talk Contents About Wikipedia Español Italiano Magyar Tiếng Việt Edit links This page was last edited on 25 September 2017 , at 17 : 03 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply .
</item 3>

<item 4>
The Mother (How I Met Your Mother)
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 4>

<item 5>
The Mother (How I Met Your Mother)
In the season 8 episode `` Band or DJ ? , '' Ted runs into Cindy on the subway and tells her that the band Barney and Robin hired to play at their wedding
cancelled at the last minute . The end result of the encounter is that Cindy 's ( now ex - ) roommate 's band plays at Barney and Robin 's wedding . The Mother
is first shown meeting Louis in `` How Your Mother Met Me '' as she is left to carry the band equipment while the now - lead band member Darren talks to his
fans . Later at MacLaren 's Pub , she tells him she 's not yet ready to date . Louis asks her to give him a call if she changes her mind and they begin dating
not long after . The Mother meets all of Ted 's best friends ( Barney , Lily , Marshall and Robin ) before she meets him . The Mother is responsible for
convincing Barney to pursue Robin , as revealed through a flashback in `` Platonish '' . In `` The Locket '' , Tracy meets Lily on a train journey .
</item 5>

<item 6>
The Mother (How I Met Your Mother)
The Mother ( How I Met Your Mother ) - wikipedia The Mother ( How I Met Your Mother ) Jump to : navigation , search Tracy McConnell How I Met Your Mother
character The Mother appearing in `` The Locket '' First appearance `` Lucky Penny ( unseen ) '' `` Something New '' ( seen ) Last appearance `` Last Forever ''
Created by Carter Bays Craig Thomas Portrayed by Cristin Milioti Information Aliases The Mother Gender Female Spouse ( s ) Ted Mosby Significant other ( s ) Max
( deceased former boyfriend ) Louis ( ex-boyfriend ) Children Penny Mosby ( daughter , born in 2015 , played by Lyndsy Fonseca ) Luke Mosby ( son , born in 2017
, played by David Henrie ) Nationality American Tracy McConnell , better known as `` The Mother '' , is the title character from the CBS television sitcom How I
Met Your Mother . The show , narrated by Future Ted , tells the story of how Ted Mosby met The Mother .
</item 6>

<item 7>
The Mother (How I Met Your Mother)
While this incident made Cindy realise that she is a lesbian , it also made the Mother decide to go back into dating , as the kiss was her first in a long time
. Some time after this , a man named Darren approaches The Mother and is welcomed into her band named Superfreakonomics . Darren gradually takes over the band .
In the season 6 opener `` Big Days '' it is revealed Ted meets his future wife `` the day of '' the wedding at which he is the best man . In the episode ``
False Positive '' Robin asks Ted to be her future best man , should she ever get married . In the episode `` Challenge Accepted '' , it is revealed that Ted
meets the mother of his children the day of Barney 's wedding . In the last episode of season 7 , `` The Magician 's Code '' it is shown that Barney will marry
Robin , and Ted will meet the mother `` the day of '' their wedding . On the premiere of season 8 , Ted 's wife appears after Barney and Robin 's wedding ,
outside at the `` Farhampton '' station while holding a yellow umbrella and her bass guitar .
</item 7>

<item 8>
The Mother (How I Met Your Mother)
April 2 , 2014 . Retrieved April 3 , 2014 . Jump up ^
http://abcnews.go.com/Entertainment/cristin-milioti-sobbed-found-characters-fate-met-mother/story?id=25947923 Jump up ^ Kuchman , Bill ( March 31 , 2014 ) . ``
' HIMYM ' Finale Instant Reaction '' . Retrieved July 7 , 2014 . Jump up ^ Guerrero , Danger ( April 4 , 2014 ) . `` Now There 's A Petition To ' Rewrite And
Reshoot ' The ' How I Met Your Mother ' Ending '' . Retrieved July 7 , 2014 . Jump up ^ Maresca , Rachel ( April 3 , 2014 ) . `` ' How I Met Your Mother '
series finale sparks online petition from fans who want ending changed '' . New York Daily News . Retrieved July 7 , 2014 . Jump up ^ Update for those who 've
been asking : Alt # himym ending will be on s9 DVD and also in the series box set .
</item 8>

<item 9>
The Mother (How I Met Your Mother)
A petition was started , aiming to rewrite and reshoot the finale . The petition has over 20,000 signatures and considerable online news coverage . On April 5 ,
2014 , Carter Bays announced on Twitter that an alternate ending would be included on the Season 9 DVD . No new material was shot for this scene . In the
alternate ending , the mother is still living when Ted is telling the story in 2030 . Notes ( edit ) Jump up ^ The Mother celebrates her 21st birthday on the
day that `` Pilot '' is set . The pilot is set on September 19 , 2005 . References ( edit ) ^ Jump up to : Debnath , Neela ( 7 September 2014 ) . `` How I Met
Your Mother alternative finale leaks online ahead of DVD release '' . The Independent . Retrieved 15 February 2015 . Jump up ^ Kreps , Daniel ( September 6 ,
2014 ) . `` Watch the Happier ' How I Met Your Mother ' Alternate Ending '' . Rolling Stone .
</item 9>

<item 10>
The Mother (How I Met Your Mother)
She declines Louis ' proposal and leaves his cottage , going to check in at Farhampton Inn . On her room 's balcony , she plays the ukulele and sings `` La Vie
en Rose '' . Ted hears her singing from his room next door . In `` Gary Blauman '' , Ted and the Mother are on their first date . Ted picks her up at her New
York City apartment and they proceed to walk to a Scottish - Mexican fusion restaurant for dinner . On the way there , Ted is telling her a story when they
nearly have a run - in with Louis . She says that she is in the `` weirdest place on earth '' right now and that it is too soon for her to be dating . Ted walks
her back to her apartment . They say goodnight and Ted begins to walk away . The Mother then stops him and asks him to finish the story he was telling her .
When the story is over , they say goodnight again . The Mother takes a step towards Ted and they kiss for the first time , before deciding to carry on their
date .
</item 10>

<item 11>
The Mother (How I Met Your Mother)
After they start talking , Mitch encourages her to pursue her dreams . The Mother expresses her desire to end poverty by taking up economics in college . On his
first day of teaching as Professor Mosby , as seen in the season 4 finale `` The Leap '' , he is seen in front of the classroom of students , one of which
Future Ted says is the titular mother . But in the first episode of season 5 , `` Definitions '' , it is revealed that he was actually in the wrong classroom --
Economics instead of Architecture . At the same time in `` How Your Mother Met Me '' , the Mother sits her first session in Economics 305 and meets another
graduate student named Cindy ( Rachel Bilson ) , whom she offers to move in with her as her roommate . They see Ted enter the room , but when he announces the
subject , The Mother thinks she is in the wrong room and runs off . She heads back to the room after seeing Ted scramble to his actual classroom . Later , in ``
Girls Versus Suits '' , Ted dates Cindy , not knowing that her roommate is his future wife .
</item 11>

<item 12>
The Mother (How I Met Your Mother)
Character history ( edit ) The Mother was born on September 19 , 1984 . The Mother , joined by her roommate Kelly awaits the arrival of her boyfriend Max only
to receive a call informing her of his death . After the funeral service , she returns to the apartment to open Max 's last gift to her -- a ukulele . The
Mother spends the next few years grieving the passing of the man she believes was her one true love . In `` Wait for It '' , it is revealed that the short story
of how they met involved her yellow umbrella . In `` No Tomorrow '' , Ted finds the umbrella at a club and takes it home after attending a St. Patrick 's Day
party which she also attended , as it had been two and a half years since the death of Max , her late boyfriend . She is still grieving , but her roommate Kelly
encourages her to go out and date again , bringing her to the same bar where Ted and Barney are celebrating . The two women run into Mitch , her old orchestra
instructor ; The Mother offers to give Mitch her cello for his work at a school and they head to her apartment .
</item 12>

<item 13>
The Mother (How I Met Your Mother)
Rolling Stone . Jump up ^ MacGregor , Rachel ( September 23 , 2014 ) . `` 8 reasons why How I Met Your Mother should 've used its alternative ending '' . Metro
UK . Jump up ^ Stransky , Tanner ( 2013 - 05 - 13 ) . `` ' How I Met Your Mother ' : Burning questions about the mother '' . Entertainment Weekly . ^ Jump up to
: Fallon , Kevin ( 2013 - 05 - 14 ) . `` ' How I Met Your Mother ' Mother Revealed : Meet Cristin Milioti '' . The Daily Beast . Jump up ^ Fallon , Kevin ( 2015
- 11 - 03 ) . `` How Cristin Milioti Met ' Fargo ' -- And Left ' How I Met Your Mother ' Behind '' . The Daily Beast . ^ Jump up to : `` How Your Mother Met Me
'' . How I Met Your Mother . Season 9 . Episode 16 . January 27 , 2014 . Jump up ^ `` Pilot '' . How I Met Your Mother .
</item 13>

<item 14>
The Mother (How I Met Your Mother)
In `` The Locket '' , Tracy meets Lily on a train journey . In `` Bass Player Wanted '' , the Mother picks up a hitchhiking Marshall , carrying his son Marvin ,
on her way to Farhampton Inn . On their way , it is revealed that the Mother is a bass player in the band , that is scheduled to play at the wedding reception .
But the band 's leader , Darren , forced her to quit . The Mother ultimately decides to confront Darren and retake the band . She ends up alone at the bar , and
while practicing a speech to give Darren , Darren walks up to her furious the groom 's best man punched him for `` no reason . '' Amused by this , the Mother
laughs , and Darren quits the band in anger . In `` How Your Mother Met Me '' , it is shown that after this incident , the Mother returns to Louis ' summer
cottage not far from the Farhampton Inn where she has been staying for the duration of the wedding weekend . As she walks in the door , Louis proposes to her ,
but she goes outside to think about it for a few minutes .
</item 14>

<item 15>
The Mother (How I Met Your Mother)
In a flashforward in `` The Lighthouse '' , Ted proposes to the Mother at the top of the lighthouse near Farhampton Inn . She immediately accepts . In another
flashfoward in `` Unpause '' , the Mother is revealed to be pregnant with their second child , Luke , in the year 2017 . She goes into labor while she and Ted
are staying at Farhampton . Name ( edit ) The Mother 's real name is not revealed until the series finale , `` Last Forever '' . When Ted meets her at the
Farhampton train station , she reveals that her name is Tracy McConnell . In the season 1 episode `` Belly Full of Turkey '' , Ted meets a stripper named Tracy
and says `` ... that , kids , is the true story of how I met your mother '' . The children react in surprise and appear to believe Ted before he admits he is
joking , which led some fans to correctly guess that The Mother 's name is Tracy .
</item 15>

<item 16>
The Mother (How I Met Your Mother)
Using Anne Hathaway and Amy Adams as examples , Thomas said that `` We did n't want it to be a big famous star because we did n't want the wider audience to
have associations with whatever actress this would be ... The whole idea is that Ted 's never seen this woman before , so it better feel that way to the
audience '' , similar to how Cobie Smulders being cast as Robin Scherbatsky had `` kept the show alive '' when it began . Bays and Thomas also did not want a
large casting call . They chose Cristin Milioti after seeing her on 30 Rock and Once ; her musical ability was also helpful , as The Mother had been described
as a band member . After competing for the role against at least two others , Milioti filmed her first scene -- for the last episode of season 8 -- having never
watched How I Met Your Mother ; she recalled , `` I had ignorance on my side . So I did n't know what it meant . '' Milioti learned of the character 's
importance only after binge watching the show during the summer .
</item 16>

<item 17>
The Mother (How I Met Your Mother)
In the video , future Ted is heard saying , `` ... When I think how lucky I am to wake up next to your mom every morning , I ca n't help but be amazed how easy
it all really was ... '' , indirectly stating that The Mother is alive . The video ends right after the train passes at Farhampton station and credits start
rolling , implying that Ted never went back to Robin as he lived a successful married life with Tracy Mosby . Contents ( hide ) 1 Casting 2 Character history
2.1 Name 3 Death 4 Notes 5 References Casting ( edit ) During its first eight seasons , the successful sitcom How I Met Your Mother often hinted at the unseen
character of The Mother . Well - known actresses often made guest appearances on the show . Many fans expected that another would play one of the most - wanted
roles in Hollywood , but creators Carter Bays and Craig Thomas wanted an unknown .
</item 17>

<item 18>
The Mother (How I Met Your Mother)
Throughout the episode , Ted notes that Cindy had spent most of their first date talking jealously about her roommate . When in Cindy and the mother 's
apartment he picks up many of The Mother 's belongings , attempting to show how compatible he and Cindy are ( thinking the items are Cindy 's ) and glimpses the
mother 's foot as she disappears into her room after taking a shower . Ted finds out at this time that she plays bass guitar in a band . Ted forgets to take the
yellow umbrella with him when he goes out and Future Ted mentions , `` this is how your mother got her yellow umbrella back . '' In `` How Your Mother Met Me ''
, it is revealed that , after Ted left the apartment , the Mother had discovered the umbrella and , upon going to question Cindy , finds her in a state . As she
tried to console her , Cindy said that she was a much better match for Ted , and began to lovingly list all of the reasons that Ted would find the mother
attractive , before spontaneously kissing her , revealing that her jealousy towards her roommate was actually a crush .
</item 18>

<item 19>
The Mother (How I Met Your Mother)
Death ( edit ) See also : Last Forever In the series finale , it is revealed that six years prior to Ted telling the story to his children , Tracy died in 2024
from an undisclosed illness . In the finale the characters do not directly state that the mother is dead . Ted says that she `` became sick '' and his children
saying that she has been `` gone '' for six years . Many fans expressed considerable disappointment to The Mother 's death . Milioti cried when she learned her
character was supposed to die , but came to accept the ending was what the writers had planned from the beginning . Bill Kuchman from Popculturology said that
The Mother was `` an amazing character '' and that `` over the course of this final season HIMYM made us care about Tracy . Kuchman said that `` asking fans to
drop all of that with a simple line about The Mother getting sick and passing away was a very difficult request '' , that the finale `` advanced too quickly ''
and that `` HIMYM was a victim of its own success on this issue '' . A petition was started , aiming to rewrite and reshoot the finale .
</item 19>

<item 20>
The Mother (How I Met Your Mother)
Jump up ^ `` Pilot '' . How I Met Your Mother . Season 1 . Episode 1 . September 19 , 2005 . CBS . ^ Jump up to : Kuchman , Bill ( April 4 , 2014 ) . `` ' How I
Met Your Mother ' ' Last Forever ' Recap : A Divisive Finale and What It Means for ' HIMYM ' '' . Retrieved July 7 , 2014 . Jump up ^ Rullo , Samantha ( 10
March 2014 ) . `` What is The Mother 's Name on ' How I Met Your Mother ' ? Episode Title Might Hold the Secret '' . Retrieved July 7 , 2014 . Jump up ^ ``
HIMYM Tomatometer Watch : Series Finale Currently Rotten - Majority of critics disappointed by ' Last Forever ' '' . Rotten Tomatoes. April 2 , 2014 . Retrieved
April 3 , 2014 .
</item 20>
=== END ITEM id=067682b03a7ca64c ===

=== ITEM id=74a2c0d8a3ee3606 ===
Gold sentences and facts:
Sentence 0: Donald Trump is the 45th and current president , inaugurated on January 20 , 2017 .
  Fact 0.0: Donald Trump is the 45th president.
  Fact 0.1: Donald Trump is the current president.
  Fact 0.2: Donald Trump was inaugurated on January 20, 2017.
Sentence 1: President of the United States of America Presidential Seal Presidential Standard Incumbent Donald Trump since January 20 , 2017 Executive Branch of the U.S. Government Executive Office of the President Style Mr. President ( informal ) The Honorable ( formal ) His Excellency ( international correspondence ) Status Head of State Head of Government Member of Cabinet Domestic Policy Council National Economic Council National Security Council Residence White House Seat Washington , D.C. Appointer Electoral College of the United States Term length Four years , renewable once ( Amendment XXII ) Constituting instrument United States Constitution Inaugural holder George Washington Formation March 4 , 1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Salary $400,000 annually Website whitehouse.gov
  Fact 1.0: The office of President of the United States of America is part of the Executive Branch of the U.S. Government.
  Fact 1.1: The incumbent is Donald Trump, since January 20, 2017.
  Fact 1.2: The office is part of the Executive Office of the President.
  Fact 1.3: The style of address is 'Mr. President' (informal), 'The Honorable' (formal), and 'His Excellency' (international correspondence).
  Fact 1.4: The office has the status of Head of State and Head of Government.
  Fact 1.5: The office is a member of the Cabinet, the Domestic Policy Council, the National Economic Council, and the National Security Council.
  Fact 1.6: The official residence is the White House.
  Fact 1.7: The seat is Washington, D.C.
  Fact 1.8: The appointer is the Electoral College of the United States.
  Fact 1.9: The term length is four years, renewable once (Amendment XXII).
  Fact 1.10: The constituting instrument is the United States Constitution.
  Fact 1.11: The inaugural holder is George Washington.
  Fact 1.12: The office was formed on March 4, 1789, which the page describes as 229 years ago.
  Fact 1.13: The salary is $400,000 annually.
  Fact 1.14: The official website is whitehouse.gov.

Retrieved items:
<item 1>
President of the United States
The President of the United States ( POTUS / ˈpoʊtəs / POH - təs ) is the head of state and head of government of the United States of America . The president
directs the executive branch of the federal government and is the commander - in - chief of the United States Armed Forces . In contemporary times , the
president is looked upon as the world 's most powerful political figure and as the leader of the only current global superpower . The role includes
responsibility for the world 's most expensive military that has the second largest nuclear arsenal . The president also leads the nation with the largest
economy by nominal GDP . The president possesses significant domestic and international hard and soft power . Article II of the Constitution establishes the
executive branch of the federal government . It vests the executive power of the United States in the president . The power includes the execution and
enforcement of federal law , alongside the responsibility of appointing federal executive , diplomatic , regulatory and judicial officers , and concluding
treaties with foreign powers with the advice and consent of the Senate .
</item 1>

<item 2>
The text identifies Mike Pence of Indiana as the 48th U.S. vice president, taking office on January 20, 2017. It outlines the vice president’s responsibilities,
including presiding over the Senate, succession to the presidency, handling presidential disabilities, and informal roles.
</item 2>

<item 3>
Vice President of the United States
Vice president of the United States - wikipedia Vice president of the United States Jump to : navigation , search For a list of office - holders , see List of
Vice Presidents of the United States . Vice President of the United States of America Vice Presidential seal Vice Presidential standard Incumbent Mike Pence
since January 20 , 2017 Executive branch of the U.S. government Office of the Vice President Style Mr. Vice President ( Informal ) The Honorable ( Formal ) Mr.
President ( When presiding over Senate ) His Excellency ( In international correspondence ) Member of Cabinet National Security Council President of the U.S.
Senate Residence Number One Observatory Circle Seat Washington , D.C. Appointer Electoral College Term length 4 years Constituting instrument U.S.
</item 3>

<item 4>
Vice President of the United States
Roles of the vice president ( edit ) This article is part of a series on the Politics of the United States of America Federal Government ( show ) Constitution
of the United States Law Taxation Legislature ( show ) United States Congress House of Representatives Speaker Paul Ryan ( R ) Majority Leader Kevin McCarthy (
R ) Minority Leader Nancy Pelosi ( D ) Congressional districts United States Senate President Mike Pence ( R ) President Pro Tempore Orrin Hatch ( R ) President
Pro Tempore Emeritus Patrick Leahy ( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer ( D ) Executive ( show ) President of the United
States Donald Trump ( R ) Vice President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive Office Judiciary ( show ) Supreme Court of the
United States Chief Justice John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of Appeals District Courts ( list ) Other tribunals
Elections ( show ) Presidential elections Midterm elections Off - year elections Political parties ( show ) Democratic Republican Third parties Federalism (
show ) State Government Governors Legislatures ( List ) State courts Local government Other countries Atlas This section needs additional citations for
verification .
</item 4>

<item 5>
President of the United States
Images of documents written by U.S. presidents Presidents of the United States ( list ) George Washington ( 1789 -- 1797 ) John Adams ( 1797 -- 1801 ) Thomas
Jefferson ( 1801 -- 1809 ) James Madison ( 1809 -- 1817 ) James Monroe ( 1817 -- 1825 ) John Quincy Adams ( 1825 -- 1829 ) Andrew Jackson ( 1829 -- 1837 )
Martin Van Buren ( 1837 -- 1841 ) William Henry Harrison ( 1841 ) John Tyler ( 1841 -- 1845 ) James K. Polk ( 1845 -- 1849 ) Zachary Taylor ( 1849 -- 1850 )
Millard Fillmore ( 1850 -- 1853 ) Franklin Pierce ( 1853 -- 1857 ) James Buchanan ( 1857 -- 1861 ) Abraham Lincoln ( 1861 -- 1865 ) Andrew Johnson ( 1865 --
1869 ) Ulysses S. Grant ( 1869 -- 1877 ) Rutherford B. Hayes ( 1877 -- 1881 ) James A.
</item 5>

<item 6>
President of the United States
It also prohibits a person from being elected to the presidency more than once if that person previously had served as president , or acting president , for
more than two years of another person 's term as president . In all , 44 individuals have served 45 presidencies ( counting Grover Cleveland 's two
non-consecutive terms separately ) spanning 57 full four - year terms . Donald Trump is the 45th and current president , inaugurated on January 20 , 2017 .
Contents ( hide ) 1 Origin 2 Powers and duties 2.1 Article I legislative role 2.2 Article II executive powers 2.2. 1 War and foreign affairs powers 2.2. 2
Administrative powers 2.2. 3 Juridical powers 2.2.
</item 6>

<item 7>
President of the United States
President of the United States - wikipedia President of the United States Jump to : navigation , search `` POTUS '' redirects here . For the political talk
radio channel , see P.O.T.U.S. ( Sirius XM ) . For other uses , see President of the United States ( disambiguation ) . For a list , see List of Presidents of
the United States . President of the United States of America Presidential Seal Presidential Standard Incumbent Donald Trump since January 20 , 2017 Executive
Branch of the U.S. Government Executive Office of the President Style Mr. President ( informal ) The Honorable ( formal ) His Excellency ( international
correspondence ) Status Head of State Head of Government Member of Cabinet Domestic Policy Council National Economic Council National Security Council Residence
White House Seat Washington , D.C. Appointer Electoral College of the United States Term length Four years , renewable once ( Amendment XXII ) Constituting
instrument United States Constitution Inaugural holder George Washington Formation March 4 , 1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Salary $400,000 annually
Website whitehouse.gov This article is part of a series on the Politics of the United
</item 7>

<item 8>
President of the United States
Kennedy ( 1961 -- 1963 ) Lyndon B. Johnson ( 1963 -- 1969 ) Richard Nixon ( 1969 -- 1974 ) Gerald Ford ( 1974 -- 1977 ) Jimmy Carter ( 1977 -- 1981 ) Ronald
Reagan ( 1981 -- 1989 ) George H.W. Bush ( 1989 -- 1993 ) Bill Clinton ( 1993 -- 2001 ) George W. Bush ( 2001 -- 2009 ) Barack Obama ( 2009 -- 2017 ) Donald
Trump ( 2017 -- present ) Presidency timelines Wilson Harding Coolidge Hoover F.D. Roosevelt Truman Eisenhower Kennedy L.B. Johnson Nixon Ford Carter Reagan
G.H.W. Bush Clinton G.W. Bush Obama Trump Book Category Chief executives of the United States Federal President of the United States State governors ( current
list ) Alabama Alaska Arizona Arkansas California list Colorado Connecticut Delaware Florida Georgia Hawaii list Idaho Illinois list Indiana list Iowa list
Kansas Kentucky list Louisiana Maine list Maryland list Massachusetts Michigan list Minnesota list Mississippi Missouri Montana Nebraska list Nevada New
Hampshire list New Jersey list New Mexico list New York list North Carolina list North Dakota list Ohio Oklahoma list Oregon
</item 8>

<item 9>
The U.S. vice president is an executive-branch officer, a Cabinet and National Security Council member, and president of the Senate. Elected through the
Electoral College for a four-year term, the vice president lives at Number One Observatory Circle in Washington, D.C. The supplied article identifies Mike Pence
as incumbent from January 20, 2017, and Paul Ryan as next in the line of succession.
</item 9>

<item 10>
President of the United States
000 annually Website whitehouse.gov This article is part of a series on the Politics of the United States of America Federal Government ( show ) Constitution of
the United States Law Taxation Legislature ( show ) United States Congress House of Representatives Speaker Paul Ryan ( R ) Majority Leader Kevin McCarthy ( R )
Minority Leader Nancy Pelosi ( D ) Congressional districts United States Senate President Mike Pence ( R ) President Pro Tempore Orrin Hatch ( R ) President Pro
Tempore Emeritus Patrick Leahy ( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer ( D ) Executive ( show ) President of the United States
Donald Trump ( R ) Vice President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive Office Judiciary ( show ) Supreme Court of the United
States Chief Justice John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of Appeals District Courts ( list ) Other tribunals
Elections ( show ) Presidential elections Midterm elections Off - year elections Political parties ( show ) Democratic Republican Third parties Federalism (
show ) State Government Governors Legislatures ( List ) State courts Local government Other countries Atlas The President of the United States ( POTUS / ˈpoʊtəs
/
</item 10>

<item 11>
President of the United States
Jump up ^ The informal term POTUS originated in the Phillips Code , a shorthand method created in 1879 by Walter P. Phillips for the rapid transmission of press
reports by telegraph . Jump up ^ The nine vice presidents who succeeded to the presidency upon their predecessor 's death or resignation and finished - out that
unexpired term are John Tyler ( 1841 ) ; Millard Fillmore ( 1850 ) ; Andrew Johnson ( 1865 ) ; Chester A. Arthur ( 1881 ) ; Theodore Roosevelt ( 1901 ) ; Calvin
Coolidge ( 1923 ) ; Harry S. Truman ( 1945 ) ; Lyndon B. Johnson ( 1963 ) ; and Gerald Ford ( 1974 ) . Jump up ^ Foreign - born American citizens who met the
age and residency requirements at the time the Constitution was adopted were also eligible for the presidency . However , this allowance has since become
obsolete . References Jump up ^ `` How To Address The President ; He Is Not Your Excellency Or Your Honor , But Mr. President '' . The New York Times . August 2
, 1891 .
</item 11>

<item 12>
President of the United States
The president is further empowered to grant federal pardons and reprieves , and to convene and adjourn either or both houses of Congress under extraordinary
circumstances . The president directs the foreign and domestic policies of the United States , and takes an active role in promoting his policy priorities to
members of Congress . In addition , as part of the system of checks and balances , Article One of the United States Constitution gives the president the power
to sign or veto federal legislation . Since the office of president was established in 1789 , its power has grown substantially , as has the power of the
federal government as a whole . Through the Electoral College , the registered voters indirectly elect the president and vice president to a four - year term .
This is the only federal election in the United States which is not decided by popular vote . Nine vice presidents became president by virtue of a president 's
intra-term death or resignation . The Twenty - second Amendment precludes any United States citizen from being elected president for a third term .
</item 12>

<item 13>
President of the United States
Administrative powers Suffice it to say that the President is made the sole repository of the executive powers of the United States , and the powers entrusted
to him as well as the duties imposed upon him are awesome indeed . William Rehnquist , Nixon v. General Services Administration , 433 U.S. 425 ( 1977 ) (
dissenting opinion ) The president is the head of the executive branch of the federal government and is constitutionally obligated to `` take care that the laws
be faithfully executed '' . The executive branch has over four million employees , including members of the military . Presidents make numerous executive branch
appointments : an incoming president may make up to 6,000 before taking office and 8,000 more while serving . Ambassadors , members of the Cabinet , and other
federal officers , are all appointed by a president with the `` advice and consent '' of a majority of the Senate . When the Senate is in recess for at least
ten days , the president may make recess appointments . Recess appointments are temporary and expire at the end of the next session of the Senate . The power of
a president to fire executive officials has long been a contentious political issue .
</item 13>

<item 14>
President of the United States
Świątczak , Wasilewska , Iwona . `` The Toughest Season in the White House '' : The Rhetorical Presidency and the State of the Union Address , 1953 -- 1992 .
PhD thesis . University of Helsinki , 2014 . ISBN 978 - 951 - 51 - 0248 - 5 . Primary sources Waldman , Michael -- Stephanopoulos , George . My Fellow Americans
: The Most Important Speeches of America 's presidents , from George Washington to George W. Bush . Sourcebooks Trade . 2003 . ISBN 1 - 4022 - 0027 - 7 Jacobs ,
Ron . Interview with Joseph G. Peschek and William Grover , authors of The Unsustainable Presidency , a book offering an analysis of the role the US President
plays in economics and politics External links Wikisource has original text related to this article : President of the United States Wikimedia Commons has media
related to Presidents of the United States . Wikiquote has quotations related to : President of the United States Official `` Executive Office of the President
'' . Retrieved January 21 , 2009 .
</item 14>

<item 15>
President of the United States
Hayes ( 1877 -- 1881 ) James A. Garfield ( 1881 ) Chester A. Arthur ( 1881 -- 1885 ) Grover Cleveland ( 1885 -- 1889 ) Benjamin Harrison ( 1889 -- 1893 ) Grover
Cleveland ( 1893 -- 1897 ) William McKinley ( 1897 -- 1901 ) Theodore Roosevelt ( 1901 -- 1909 ) William H. Taft ( 1909 -- 1913 ) Woodrow Wilson ( 1913 -- 1921
) Warren G. Harding ( 1921 -- 1923 ) Calvin Coolidge ( 1923 -- 1929 ) Herbert Hoover ( 1929 -- 1933 ) Franklin D. Roosevelt ( 1933 -- 1945 ) Harry S. Truman (
1945 -- 1953 ) Dwight D. Eisenhower ( 1953 -- 1961 ) John F. Kennedy ( 1961 -- 1963 ) Lyndon B.
</item 15>

<item 16>
Vice President of the United States
Senate vice presidential bust collection In fiction Presidents actors Vice Presidents actors Candidates Line of succession U.S. Government Portal Biography
Portal Presidents of the United States Presidential line of succession in the United States of America Vice President ( Mike Pence ) Speaker of the House of
Representatives ( Paul Ryan ) President pro tempore of the Senate ( Orrin Hatch ) Secretary of State ( Mike Pompeo ) Secretary of the Treasury ( Steven Mnuchin
) Secretary of Defense ( Jim Mattis ) Attorney General ( Jeff Sessions ) Secretary of the Interior ( Ryan Zinke ) Secretary of Agriculture ( Sonny Perdue )
Secretary of Commerce ( Wilbur Ross ) Secretary of Labor ( Alex Acosta ) Secretary of Health and Human Services ( Alex Azar ) Secretary of Housing and Urban
Development ( Ben Carson ) Secretary of Transportation ( Elaine Chao ) Secretary of Energy ( Rick Perry ) Secretary of Education ( Betsy DeVos ) Secretary of
Veterans Affairs ( Robert Wilkie ) Secretary of Homeland Security ( Kirstjen Nielsen ) Jump up ^ Although Elaine Chao is the current Secretary of Transportation
, she is not a natural - born citizen ( acquired U.S. citizenship by naturalization ) and thus ineligible for the presidency .
</item 16>

<item 17>
The U.S. president is head of state and government, leads the executive branch, and commands the armed forces. Article II grants powers to enforce federal laws,
appoint officials, negotiate treaties with Senate consent, issue pardons, and convene Congress. The president shapes domestic and foreign policy and may sign or
veto legislation; Congress can override vetoes by a two-thirds vote. Elected indirectly through the Electoral College, presidents serve four-year terms and may
not be elected more than twice. The office,
</item 17>

<item 18>
The U.S. president is both head of state and head of government, leads the executive branch, and lives at the White House in Washington, D.C. The Electoral
College elects the president to a four-year term, renewable once under the 22nd Amendment. The office was established by the Constitution in 1789; George
Washington was its first holder. The excerpt identifies Donald Trump as president from January 20, 2017, and lists an annual salary of $400,000.
</item 18>

<item 19>
President of the United States
Before executing the powers of the office , a president is constitutionally required to take the presidential oath : I do solemnly swear ( or affirm ) that I
will faithfully execute the Office of President of the United States , and will to the best of my Ability , preserve , protect , and defend the Constitution of
the United States . Presidents have traditionally palmed a Bible while taking the oath and have added , `` So help me God ! '' to the end of the oath . Although
the oath may be administered by any person authorized by law to administer oaths , presidents are traditionally sworn in by the Chief Justice of the United
States , except when vice presidents have succeeded to the presidency due to a president 's death or resignation . Tenure and term limits Franklin D. Roosevelt
was elected to four terms as President of the United States . Since ratification of the Twenty - second Amendment in 1951 , no one can be elected president more
than twice . The term of office for the president is four years . As the first president , George Washington set an unofficial precedent by serving only two
terms .
</item 19>

<item 20>
The text lists U.S. presidents from John F. Kennedy (1961–1963) through Donald Trump (2017–present), including their terms: Johnson, Nixon, Ford, Carter,
Reagan, George H.W. Bush, Clinton, George W. Bush, and Obama. It also names earlier presidents in a timeline and includes a category heading for U.S. chief
executives and a partial list of state governors.
</item 20>
=== END ITEM id=74a2c0d8a3ee3606 ===
