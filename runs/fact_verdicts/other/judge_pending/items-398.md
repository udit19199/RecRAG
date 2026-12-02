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

=== ITEM id=1408bba791510228 ===
Gold sentences and facts:
Sentence 0: Draft lotteries were conducted again in 1970 ( for those born in 1951 ) and from 1971 to 1975 ( for 1952 to 1956 births ) . The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct expired on June 30 , 1973 .
  Fact 0.0: Draft lotteries were conducted again in 1970 for men born in 1951.
  Fact 0.1: Draft lotteries were conducted from 1971 to 1975 for men born from 1952 to 1956.
  Fact 0.2: The draft numbers issued in 1972 were never used the next year to call men for induction into service.
  Fact 0.3: The last call for induction was on December 7.
  Fact 0.4: Authority to induct expired on June 30, 1973.
Sentence 1: On December 1 , 1969 , the Selective Service System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men for military service since 1942 .
  Fact 1.0: On December 1, 1969, the Selective Service System of the United States conducted two lotteries.
  Fact 1.1: The 1969 lotteries determined the order of call to military service in the Vietnam War.
  Fact 1.2: The 1969 lotteries were for men born from 1944 to 1950.
  Fact 1.3: The 1969 lotteries occurred during a period of conscription from just before World War II to 1973.
  Fact 1.4: The 1969 lotteries were the first time a lottery system had been used to select men for military service since 1942.

Retrieved items:
<item 1>
Gerald Ford
forces . The accords had been negotiated by United States National Security Advisor Kissinger and North Vietnamese politburo member Lê Đức Thọ . South
Vietnamese President Nguyen Van Thieu was not involved in the final negotiations , and publicly criticized the proposed agreement . However , anti-war pressures
within the United States forced Nixon and Kissinger to pressure Thieu to sign the agreement and enable the withdrawal of American forces . In multiple letters
to the South Vietnamese president , Nixon had promised that the United States would defend Thieu 's government , should the North Vietnamese violate the accords
. In December 1974 , months after Ford took office , North Vietnamese forces invaded the province of Phuoc Long . General Trần Văn Trà sought to gauge any South
Vietnamese or American response to the invasion , as well as to solve logistical issues , before proceeding with the invasion . As North Vietnamese forces
advanced , Ford requested Congress approve a $722 million aid package for South Vietnam , funds that had been promised by the Nixon administration . Congress
voted against the proposal by a wide margin . Senator Jacob K. Javits offered `` ... large sums for evacuation , but not one nickel for military aid '' .
</item 1>

<item 2>
Draft lottery (1969)
`` Nonrandom Risk : The 1970 Draft Lottery '' . Journal of Statistics Education 5.2 ( 1997 ) . -- The online edition includes instructions for getting the data
online and a lesson plan for statistics class using the 1970 and 1971 draft lottery data . ^ Jump up to : `` The Vietnam Lotteries '' . Selective Service System
. June 18 , 2009 . Archived from the original on October 6 , 2012 . Jump up ^ Henk Tijms . `` Understanding Probability '' . Cambridge University Press . p. 101
. ^ Jump up to : `` Vietnam War - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^ Chambers , John W. ( 1999 ) . The Oxford
Companion to American Military History . Oxford University Press . p. 180 . ISBN 0 - 19 - 507198 - 0 . Jump up ^ 91st U.S. Congress .
</item 2>

<item 3>
Draft lottery (1969)
Due to the heavy demand for military personnel , the United States required more than what the regular military could provide , causing the acceleration of the
draft . Between 1965 and 1972 the draft provided 2,215,000 service members to the U.S. military . Previously in the United States , during the War of 1812 ,
President Madison established a commission to recommend the best ways to raise military manpower ; to keep the draft or to institute a volunteer army . After
much debate within the Nixon administration and Congress , it was decided that an all - volunteer force was affordable , feasible , and would enhance the nation
's security . President Richard Nixon issued an executive order prescribing regulations for random selection by the United States Selective Service on November
26 , 1969 . In the 1960s anti-war movements started to occur in the U.S. , mainly among those on college campuses and in more leftist circles , especially those
who embraced the `` hippie '' lifestyle . College students were entitled to a deferment ( 2 - S status ) but were subject to the draft if they dropped out or
graduated . In 1967 , the number of U.S.
</item 3>

<item 4>
Gerald Ford
President Thieu resigned on April 21 , 1975 , publicly blaming the lack of support from the United States for the fall of his country . Two days later , on
April 23 , Ford gave a speech at Tulane University . In that speech , he announced that the Vietnam War was over `` ... as far as America is concerned '' . The
announcement was met with thunderous applause . South Vietnamese refugees arrive on a U.S. Navy vessel during Operation Frequent Wind 1,373 U.S. citizens and
5,595 Vietnamese and third country nationals were evacuated from the South Vietnamese capital of Saigon during Operation Frequent Wind . In that operation ,
military and Air America helicopters took evacuees to U.S. Navy ships off - shore during an approximately 24 - hour period on April 29 to 30 , 1975 ,
immediately preceding the fall of Saigon . During the operation , so many South Vietnamese helicopters landed on the vessels taking the evacuees that some were
pushed overboard to make room for more people .
</item 4>

<item 5>
Gerald Ford
Pardon given by President Ford under Proclamation 4313 Draft dodgers and Deserters ( edit ) On September 16 , shortly after he announced the Nixon pardon , Ford
introduced a conditional amnesty program for Vietnam War draft dodgers who had fled to countries such as Canada , and for military deserters , in Presidential
Proclamation 4313 . The conditions of the amnesty required that those reaffirm their allegiance to the United States and serve two years working in a public
service job or a total of two years service for those who had served less than two years of honorable service in the military . The program for the Return of
Vietnam Era Draft Evaders and Military Deserters established a Clemency Board to review the records and make recommendations for receiving a Presidential Pardon
and a change in Military discharge status . Full pardon for draft dodgers came in the Carter Administration . Administration officials ( edit ) Upon assuming
office , Ford inherited Nixon 's Cabinet . During Ford 's brief administration , all members were replaced except Secretary of State Kissinger and Secretary of
the Treasury William E. Simon . Ford 's dramatic reorganization of his Cabinet in the fall of 1975 has been referred to by political commentators as the ``
Halloween Massacre '' .
</item 5>

<item 6>
Draft lottery (1969)
The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct
expired on June 30 , 1973 . The 1972 to 1975 lottery numbers were used to call some men born 1953 to 1956 for physical exams . The highest number called for a
physical was 215 ( for tables 1970 through 1976 ) . Origins and consequences ( edit ) The reason for the 1969 draft was to add personnel to a war to stop the
spread of communism in Vietnam . After World War II , Japan left Vietnamese Emperor Bao Dai in command . Ho Chi Minh , another Vietnamese leader , saw this as
an opportunity to strike and took over Hanoi . Ho Chi Minh then set up the Democratic Republic of Vietnam . Emperor Bo , in the South , set up the Vietnam State
with Saigon as the capital . Ho Chi Minh was basing his political structure off of the communist states such as Russia while Emperor Bao Dai in the south wanted
a Vietnam that was modeled after the west , like the United States .
</item 6>

<item 7>
Draft lottery (1969)
had only committed around 800 personnel to train and outfit the South Vietnamese . In 1961 , the John F. Kennedy administration started working under the ``
Domino Theory , '' which stated that if South Vietnam was to fall to the North , then other places in southeast Asia were to become vulnerable to the communists
as well . This caused President Kennedy to begin sending additional American soldiers to Vietnam . By 1962 , there were around 9,000 personnel in Vietnam . In
1963 , a coup was organized by South Vietnamese generals which resulted in the death of Diem . President Lyndon B. Johnson increased U.S. personnel in Vietnam
due to the political instability in the country . In August 1964 , two U.S. warships were attacked by North Vietnamese torpedo boats . Johnson issued an attack
order against North Vietnam , and Congress passed a motion which gave him more authority over military decisions . In 1965 , President Johnson had sent 82,000
troops to Vietnam , and his officials wanted another 175,000 .
</item 7>

<item 8>
Draft lottery (1969)
Last modified 2009 - 03 - 24 . Confirmed 2011 - 05 - 26 . -- contemporary news stories , images of Official Orders ( call to physical exam , call to report ) ,
lottery results , Draft Board classifications , Vietnam troop levels , induction statistics 1917 -- 73 . David Lane ( 2003 ) . Introduction to Graphs : Clearing
Up the Draft with Graphs . Connexions. 18 July 2003 . Confirmed 2011 - 05 - 26 . -- list of draft ranks , additional analysis . Selective Service System ( 2009
) . The Vietnam Lotteries . SSS : History and Records . Last updated 2015 - 09 - 19 . Norton Starr ( 1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
Journal of Statistics Education 5.2 ( 1997 ) . Confirmed 2011 - 05 - 26 . -- The online edition includes instructions for getting the data online and a lesson
plan for statistics class using the 1970 and 1971 draft lottery data .
</item 8>

<item 9>
Draft lottery (1969)
( 1969 ) . `` The Cost of the Draft and the Cost of Ending the Draft '' . American Economic Review . 59 ( 3 ) . Jump up ^ Ifill , Gwen ( 13 February 1992 ) . ``
THE 1992 CAMPAIGN : New Hampshire ; Clinton Thanked Colonel in ' 69 For ' Saving Me From the Draft ' '' -- via NYTimes.com . ^ Jump up to : Rosenblatt , J.R. ;
Filliben , J.J. ( 1971 ) . `` Randomization and the Draft Lottery '' . Science . 171 : 306 -- 08 . doi : 10.1126 / science. 171.3968. 306 . Jump up ^ `` How the
U.S. Draft Works '' . HowStuffWorks. 2001 - 10 - 18 . Retrieved 2017 - 12 - 05 . External links ( edit ) Landscaper.net ( 2009 ) . The Military Draft and 1969
Draft Lottery for the Vietnam War . Last modified 2009 - 03 - 24 .
</item 9>

<item 10>
Draft lottery (1969)
In 1967 , the number of U.S. military personnel in Vietnam was around 500,000 . The war was costing the U.S. $25 billion a year , and many of the young men
drafted were being sent to a war they wanted no part of . Martin Luther King Jr. also started to support the anti-war movement on the grounds of it being
immoral and the amount of African Americans that were being killed . November 15 , 1969 marked the largest anti war movement in the history of the United States
. This protest featured many anti-war political speakers and popular singers of the time . Many people at the time saw Richard Nixon as a liar ; when he took
office , he claimed that he would begin troop withdrawals from Vietnam immediately . After ten months of being in office , the president had yet to start
withdrawals , anyone and the people felt lied to . Later , president Nixon claimed to have been watching sports as the anti-war demonstration took place outside
the White House . The 1970s were a time of turmoil in the United States , beginning with the civil rights movement which set the standards for practices by the
anti-war movement .
</item 10>

<item 11>
Draft lottery (1969)
Present day use ( edit ) The military draft method used back in the 1950s and 1960s involved using dates and numbers mixed randomly and then drawn to decide who
would go to war . In the present - day , not much has changed on how the draft would be conducted if it was ever needed . The Selective Service Committee who
presides over the draft procedures still have a large tumbler that holds all the number and dates that will be drawn to select candidates and the only thing
that seems to have changed between the method of the past and the present one is that instead of using pieces of paper in blue capsules the SSC now uses ping
pong balls with the dates and numbers on them . References ( edit ) Jump up ^ Selective Service System . `` 1970 Draft Lottery Results drawn December 1 , 1969
sorted by date '' . Archived from the original on 15 September 2012 . Retrieved 26 May 2012 . See also sorted by numeric order . ^ Jump up to : Norton Starr (
1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
</item 11>

<item 12>
Draft lottery (1969)
New York Times . p. 66 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Draft_lottery_(1969)&oldid=836891138 '' Categories : Vietnam War
Conscription in the United States 1969 in military history 1969 in the United States 1969 establishments in the United States 1973 disestablishments in the
United States Lotteries Hidden categories : Articles lacking in - text citations from October 2017 All articles lacking in - text citations All pages needing
factual verification Wikipedia articles needing factual verification from March 2010 All articles with unsourced statements Articles with unsourced statements
from December 2009 Talk Contents About Wikipedia Add links This page was last edited on 17 April 2018 , at 13 : 36 . About Wikipedia
</item 12>

<item 13>
Gerald Ford
Ford felt truly annoyed and thought the chance for peace was jeopardized . It was , since the September 1974 ban on arms to Turkey , the second major
congressional intrusion upon the President 's foreign policy prerogatives . The following summer months were described by Ford as an American - Israeli `` war
of nerves '' or `` test of wills '' . After much bargaining , the Sinai Interim Agreement ( Sinai II ) , was formally signed on September 1 , and aid resumed .
Vietnam ( edit ) Ford and his daughter Susan watch as Henry Kissinger shakes hands with Mao Zedong , December 2 , 1975 One of Ford 's greatest challenges was
dealing with the continued Vietnam War . American offensive operations against North Vietnam had ended with the Paris Peace Accords , signed on January 27 ,
1973 . The accords declared a cease fire across both North and South Vietnam , and required the release of American prisoners of war . The agreement guaranteed
the territorial integrity of Vietnam and , like the Geneva Conference of 1954 , called for national elections in the North and South . The Paris Peace Accords
stipulated a sixty - day period for the total withdrawal of U.S. forces .
</item 13>

<item 14>
Draft lottery (1969)
Draft lottery ( 1969 ) - wikipedia Draft lottery ( 1969 ) Jump to : navigation , search This article includes a list of references , but its sources remain
unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise citations . ( October 2017 ) ( Learn how
and when to remove this template message ) Representative Alexander Pirnie ( R - NY ) drawing the first number . On December 1 , 1969 , the Selective Service
System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These
lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men
for military service since 1942 . The lottery numbers assigned in December 1969 were used during calendar year 1970 both to call for induction and to call for
physical examination , a preliminary call covering more men .
</item 14>

<item 15>
Draft lottery (1969)
Others left the country , commonly moving to Canada . The number of American citizens who moved to Canada during the Vietnam war because of the draft is
estimated to be around 125,000 ; it is believed that about half returned to the United States after the Nixon era ( when the war was also over ) ( 1975 ) .
Modification ( edit ) Lottery procedure was improved the next year although public discontent continued to grow until `` authority to induct expired on June 30
, 1973 '' . In 1970 , covering 1951 birthdates for use during 1971 ( sometimes called the 1971 draft ) , scientists at the National Bureau of Standards prepared
78 random permutations of the numbers 1 to 366 using random numbers selected from published tables . From the 78 permutations , 25 were selected at random and
transcribed to calendars using 1 = January 1 , 2 = January 2 , ... 365 = December 31 . Those calendars were sealed in envelopes. 25 more permutations were
selected and sealed in 25 more envelopes without transcription to calendars . The two sets of 25 envelopes were furnished to the Selective Service System .
</item 15>

<item 16>
Gerald Ford
Other helicopters , having nowhere to land , were deliberately crash landed into the sea after dropping off their passengers , close to the ships , their pilots
bailing out at the last moment to be picked up by rescue boats . Many of the Vietnamese evacuees were allowed to enter the United States under the Indochina
Migration and Refugee Assistance Act . The 1975 Act appropriated $455 million toward the costs of assisting the settlement of Indochinese refugees . In all ,
130,000 Vietnamese refugees came to the United States in 1975 . Thousands more escaped in the years that followed . Mayaguez and Panmunjom ( edit ) North
Vietnam 's victory over the South led to a considerable shift in the political winds in Asia , and Ford administration officials worried about a consequent loss
of U.S. influence there . The administration proved it was willing to respond forcefully to challenges to its interests in the region on two occasions , once
when Khmer Rouge forces seized an American ship in international waters and again when American military officers were killed in the demilitarized zone ( DMZ )
between North and South Korea . The first crisis was the Mayaguez incident .
</item 16>

<item 17>
Draft lottery (1969)
Jump up ^ 91st U.S. Congress . `` AN ACT To amend the Military Selective Service Act of 1967 ... '' ( pdf ) . United States Government Printing Office . ( Pub.
L. 91 -- 124 , 83 Stat. 220 , enacted November 26 , 1969 ) Jump up ^ Peters , Gerhard ; Woolley , John T. `` Richard Nixon : `` Executive Order 11497 - Amending
the Selective Service Regulations to Prescribe Random Selection , '' November 26 , 1969 `` . The American Presidency Project . University of California - Santa
Barbara . ^ Jump up to : `` Vietnam War Protests - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^
https://www.nytimes.com/1984/09/02/us/college-enrollment-linked-to-vietnam-war.html , https://timesmachine.nytimes.com/timesmachine/1967/03/19/107186611.pdf
Jump up ^ Fisher , Anthony C. ( 1969 ) .
</item 17>

<item 18>
Draft lottery (1969)
The North and the South began armed conflict against one another until the battle of Dien Bien Phu in 1954 ended with the Viet Minh forces as the victor .
Afterwards at the Geneva conference Vietnam was split along the 17th latitude . There was supposed to be a reunification election in 1956 but another leader
took over the South . Ngo Dinh Diem took over leadership from Emperor Bao Dai who took a very hard stance against communism . In other parts of the world , the
Cold War was intensifying between Soviet Russia and the United States . The U.S. was becoming more rigid in its policies with the communist allies of Russia .
President Dwight D. Eisenhower started supporting the South Vietnamese who were also against the communist north . The U.S. begun training and equipping Diem 's
forces with weapons . Conflicts between communist sympathizers began occurring in the South . At the time , the U.S. had only committed around 800 personnel to
train and outfit the South Vietnamese .
</item 18>

<item 19>
Draft lottery (1969)
The 1969 draft lottery only encouraged resentment of the Vietnam War and the draft . It strengthened the anti-war movement , and all over the United States ,
people decried discrimination by the draft system `` against low - education , low - income , underprivileged members of society '' . The draft lottery had
social and economic consequences because it generated resistance to military service and the resisters , draft evaders or `` draft dodgers '' , were generally
young , well - educated , healthy men . The fear of military service in Vietnam influenced many young men born in the late 1940s to join the National Guard .
These young men were aware that the National Guard would be unlikely to send its soldiers to Vietnam . Many men were unable to join the National Guard , even
though they had passed their physicals , because many state National Guards had long waiting lists just to enlist . Still others chose legal sanctions such as
imprisonment , either showing their disapproval by burning their draft cards or draft letters , or simply not presenting themselves for the military service
test . Others left the country , commonly moving to Canada .
</item 19>

<item 20>
Gerald Ford
The first crisis was the Mayaguez incident . In May 1975 , shortly after the fall of Saigon and the Khmer Rouge conquest of Cambodia , Cambodians seized the
American merchant ship Mayaguez in international waters . Ford dispatched Marines to rescue the crew , but the Marines landed on the wrong island and met
unexpectedly stiff resistance just as , unknown to the U.S. , the Mayaguez sailors were being released . In the operation , two military transport helicopters
carrying the Marines for the assault operation were shot down , and 41 U.S. servicemen were killed and 50 wounded while approximately 60 Khmer Rouge soldiers
were killed . Despite the American losses , the operation was seen as a success in the United States and Ford enjoyed an 11 - point boost in his approval
ratings in the aftermath . The Americans killed during the operation became the last to have their names inscribed on the Vietnam Veterans Memorial wall in
Washington , D.C. Some historians have argued that the Ford administration felt the need to respond forcefully to the incident because it was construed as a
Soviet plot .
</item 20>
=== END ITEM id=1408bba791510228 ===

=== ITEM id=ae415607f0d9d3f6 ===
Gold sentences and facts:
Sentence 0: In 1991 , the brainwashed super-soldier James `` Bucky '' Barnes is dispatched from a Hydra base in Siberia to intercept an automobile carrying a case of super-soldier serum . In the present day , approximately one year after Ultron 's defeat in the nation of Sokovia at the hands of the Avengers , Steve Rogers , Natasha Romanoff , Sam Wilson , and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos . Rumlow blows himself up , hoping to kill Rogers . When Maximoff throws the explosion into the sky with telekinesis , it damages a nearby building , killing several Wakandan humanitarian workers .
  Fact 0.0: In 1991, the brainwashed super-soldier James 'Bucky' Barnes was dispatched from a Hydra base in Siberia.
  Fact 0.1: In 1991, James 'Bucky' Barnes was dispatched to intercept an automobile carrying a case of super-soldier serum.
  Fact 0.2: In the present day, Ultron's defeat in the nation of Sokovia at the hands of the Avengers happened approximately one year earlier.
  Fact 0.3: Ultron was defeated in the nation of Sokovia by the Avengers.
  Fact 0.4: In the present day, Steve Rogers, Natasha Romanoff, Sam Wilson, and Wanda Maximoff stop Brock Rumlow from stealing a biological weapon from a lab in Lagos.
  Fact 0.5: Brock Rumlow blows himself up.
  Fact 0.6: Brock Rumlow hoped to kill Steve Rogers by blowing himself up.
  Fact 0.7: Wanda Maximoff throws the explosion into the sky with telekinesis.
  Fact 0.8: The explosion damages a nearby building.
  Fact 0.9: The explosion killed several Wakandan humanitarian workers.

Retrieved items:
<item 1>
Captain America: Civil War
We wanted to figure out very personal reasons why everyone 's relationship to this idea of registration is going to become complicated . That 's what the
relationship between Steve and Bucky allowed us to do , to get very personal in terms of why people would lean one way or the other . '' Executive producer Nate
Moore added that `` it felt like it was kind of the right time '' to adapt `` Civil War '' given The Avengers , plus many of the Phase Two films ( Thor : The
Dark World , The Winter Soldier , and Avengers : Age of Ultron ) , all dealt with `` world - ending experiences . We felt like we had to tell the next step in
that story , which is ... what is the world 's reaction ? '' In November 2014 , Daniel Brühl joined the cast in an unspecified role , while Anthony Mackie and
Frank Grillo were confirmed to return as Sam Wilson / Falcon and Brock Rumlow / Crossbones , respectively .
</item 1>

<item 2>
Captain America: Civil War
The lead - up to the film 's release culminated in a massive online vote across Google , YouTube , and Twitter for either Team Captain America or Team Iron Man
. Marvel Comics released a four - issue comic prelude by writer Will Corona Pilgrim and artist Szymon Kudranski , beginning in December 2015 , that adapted the
events of Iron Man 3 and Captain America : The Winter Soldier . On February 10 , Marvel Comics released another comic prelude , a single - issue infinite comic
set between The Winter Soldier and Civil War . Written again by Pilgrim , the comic is told from the perspectives of Barnes , Rumlow , and Rogers , showing how
each ended up where they begin Civil War . Art for each character 's perspective is provided by Lee Ferguson , Goran Sudžuka , and Guillermo Mogorron ,
respectively . Home media ( edit ) Captain America : Civil War was released on digital download by Walt Disney Studios Home Entertainment on September 2 , 2016
, and on Blu - ray , Blu - ray 3D and DVD on September 13 , 2016 .
</item 2>

<item 3>
Captain America: Civil War
Captain America : Civil War - Wikipedia Captain America : Civil War Jump to : navigation , search Captain America : Civil War Theatrical release poster Directed
by Anthony Russo Joe Russo Produced by Kevin Feige Screenplay by Christopher Markus Stephen McFeely Based on Captain America by Joe Simon Jack Kirby Starring
Chris Evans Robert Downey Jr . Scarlett Johansson Sebastian Stan Anthony Mackie Don Cheadle Jeremy Renner Chadwick Boseman Paul Bettany Elizabeth Olsen Paul
Rudd Emily VanCamp Tom Holland Frank Grillo William Hurt Daniel Brühl Music by Henry Jackman Cinematography Trent Opaloch Edited by Jeffrey Ford Matthew Schmidt
Production company Marvel Studios Distributed by Walt Disney Studios Motion Pictures Release date April 12 , 2016 ( 2016 - 04 - 12 ) ( Dolby Theatre ) May 6 ,
2016 ( 2016 - 05 - 06 ) ( United States ) Running time 147 minutes Country United States Language English Budget $250 million Box office $1.153 billion Captain
America : Civil War is a 2016 American superhero film based on the Marvel Comics character Captain America , produced by Marvel Studios and distributed by Walt
Disney Studios Motion Pictures .
</item 3>

<item 4>
Captain America: Civil War
The film 's Southeast Asia premiere was held on April 21 at the Marina Bay Sands resort in Singapore , while the European premiere took place at Vue Cinemas in
Westfield London on April 26 . The film was released internationally starting from April 27 , releasing in 61 countries its first weekend , including the United
Kingdom on April 29 . The North America release on May 6 , took place in over 4,200 theaters , of which 3,300 were in 3D , along with 378 IMAX theaters , 480
premium large - format , and 161 D - Box locations . Internationally , the film opened in 955 IMAX theaters , while South Korea saw Civil War open in an ``
unprecedented '' 1,989 theaters . In September 2014 , TNT acquired the cable broadcast rights for Captain America : Civil War to air two years after its
theatrical release . Marketing ( edit ) In early July 2015 , Marvel began a viral marketing campaign for Ant - Man featuring Leslie Bibb , reprising her role
from the Iron Man films as journalist Christine Everhart , reporting for the faux news program , WHIH Newsfront .
</item 4>

<item 5>
Captain America: Civil War
On each of the character 's ties to the plot , Anthony Russo said that each character was examined on a personal level to see how they would respond to the idea
of registration . On the portrayal of each character , Joe Russo said that he and his brother had strong `` emotional '' and `` psychological connection ( s )
to ( these ) characters '' as children , adding , `` We want to reach into that and understand what elementally motivated you to love the character . That 's
what we try to bring out in the characters now . '' He also mentioned that they were `` trying to honor the feeling of naturalism and to honor the feeling of
reality ( with the film ) . '' After the reveal of the film 's full cast , many outlets and fans began referring to the film as `` Avengers 2.5 `` , given the
variety and ensemble nature of the cast , usually reserved for the Avengers films , and the fact that the film no longer felt like a Captain America - centric
one , as with The Winter Soldier . In response to this , Feige said , `` What 's fun about Civil War though is , as you know from the comics , it 's a very
simple story .
</item 5>

<item 6>
Captain America: Civil War
In August 2014 , the Russos stated that the film would be set `` a couple years '' after The Winter Soldier , and would continue to focus on Steve Rogers '
relationship with Bucky Barnes as well as the political themes related to Captain America . Anthony stated , `` The character was invented for an explicitly
political purpose . So it 's hard to get away from that nature . '' The Russos also said that they would be `` bringing some new elements to the table that will
give us a twist on Winter Soldier '' , and indicated that filming was scheduled to begin in Atlanta . They described themselves as `` ecstatic '' with a first
draft of the screenplay submitted by Markus and McFeely , and also stated that the film 's title would be announced `` in a month or so at most '' , and that
the concept and title for the film came from Feige , who had it `` for a while '' . In September , Joe expanded by saying the film would have another `` big
idea that alters the universe as a whole in some way '' similar to S.H.I.E.L.D. falling in The Winter Soldier .
</item 6>

<item 7>
Captain America: Civil War
Archived from the original on October 30 , 2016 . Captain America : Civil War Captain America Joe Simon Jack Kirby Alter egos Steve Rogers Isaiah Bradley
William Nasland Jeffrey Mace William Burnside John Walker James Buchanan Barnes Sam Wilson Supporting characters Rikki Barnes Battlestar Black Widow Bucky Peggy
Carter Sharon Carter Demolition Man ( D - Man ) Diamondback Falcon Jack Flag Free Spirit Golden Girl Howling Commandos Invaders Nuke Redwing Rick Jones Nomad
Jack Monroe Enemies A.I.M. Aleksander Lukin Armadillo Arnim Zola Baron Blood Baron Strucker Baron Zemo Heinrich Zemo Helmut Zemo Batroc the Leaper Blackwing
Circus of Crime Crossbones Doctor Faustus Doughboy Flag - Smasher Grand Director Hate - Monger Hydra Master Man MODOK Protocide Red Skull Scourge of the
Underworld Secret Empire Serpent Society Serpent Squad Sin Slug Superia Viper Madame Hydra Watchdogs Publications Captain America Captain America ( vol.
</item 7>

<item 8>
Captain America: Civil War
The film was completed on April 4 , 2016 . Later in April , Alfre Woodard and Jim Rash were revealed to be cast in the film , while Feige explained that Black
Panther director Ryan Coogler contributed some dialogue for Black Panther in several scenes during reshoots . At the film 's premiere , it was revealed that
Marisa Tomei appears in the film as May Parker , Peter Parker 's aunt . Visual effects ( edit ) Original ( top ) and postvisualization ( bottom ) shots of the
fight scene at Leipzig / Halle Airport Nearly 20 visual effects studios worked on Captain America : Civil War including Industrial Light & Magic ( ILM ) , Lola
VFX , Method Studios , Luma Pictures , Dneg , Image Engine , Trixter , Cinesite , and The Third Floor amongst others . Lola VFX de-aged Downey Jr. in a scene
that involved a younger holographic version of himself . Lola VFX 's visual effects supervisor , Trent Claus said , `` In this case , we analyzed footage of Mr.
</item 8>

<item 9>
Captain America: Civil War
Satisfied that he got Stark and Rogers to fight each other , Zemo attempts suicide , but T'Challa stops him and takes him to the authorities . In the aftermath
, Stark provides Rhodes with exoskeletal leg braces that allow him to walk again , while Rogers breaks his allies out of the Raft . In a mid-credits scene ,
Barnes , granted asylum in Wakanda , chooses to return to cryogenic sleep until a cure for his brainwashing is found . In a post-credits scene , Parker tests a
new gadget built by Stark . Cast ( edit ) ( L-R ) Nate Moore , Kevin Feige , the Russo brothers , Paul Bettany , Daniel Brühl , Robert Downey , Jr. , Chris
Evans , Tom Holland , Paul Rudd , Elizabeth Olsen , Jeremy Renner , Anthony Mackie , Sebastian Stan , and Emily VanCamp at the London premiere Chris Evans as
Steve Rogers / Captain America : The leader of a faction of Avengers against regulation ; a World War II veteran who was enhanced to the peak of human
physicality and frozen in suspended animation , before waking up in the modern world .
</item 9>

<item 10>
Captain America: Civil War
Following positive reactions to test screenings of The Winter Soldier , the Russo brothers were brought back to direct in early 2014 . The film 's title and
premise were revealed in October 2014 , along with Downey 's casting ; additional cast members joined in the following months . Principal photography began in
April 2015 at Pinewood Atlanta Studios in Fayette County , Georgia , and continued in the Metro Atlanta area before concluding in Germany in August 2015 , with
the film being the first to use IMAX 's digital 2D cameras ( for the film 's central airport fight sequence ) . Visual effects were provided by nearly 20
different studios during the post-production process . Captain America : Civil War held its world premiere in Los Angeles on April 12 , 2016 , and was released
in the United States on May 6 , 2016 , in 3D and IMAX 3D . The film became a critical and commercial success , grossing over $1.1 billion worldwide , making it
the highest - grossing film of 2016 and , at the time , the 12th - highest - grossing film ever .
</item 10>

<item 11>
Captain America: Civil War
In one program , Everhart discusses events leading to Captain America : Civil War . The post-credits scene for Ant - Man featured footage shot by the Russo
brothers for Captain America : Civil War , showing Wilson and Rogers with Barnes in their custody , and unable to contact Stark because of `` the accords '' ;
Wilson mentions that he `` know ( s ) a guy '' , implying Lang . Feige explained that when the post-credit sequence appears in Civil War it may appear with ``
different takes ... different angles . '' Stan said the scene was shot in early May 2015 , and would appear in the middle of Civil War . The first footage of
the film debuted in August 2015 at the D23 Expo . Additional footage was shown in September 2015 at the Asia Pop Comic Convention . The footage shown at the D23
Expo and 2015 Asia Pop Comic Convention received an overwhelmingly positive response from the audiences . The first trailer for the film debuted on Jimmy Kimmel
Live ! on November 25 , 2015 , and within hours became the number one trending topic on Twitter .
</item 11>

<item 12>
Captain America: Civil War
Woodard was suggested for the role by Downey before Marvel Studios learned of her casting in Luke Cage . Jim Rash appears as a faculty member at MIT , while
Stan Lee makes a cameo appearance as a FedEx deliveryman , and co-director Joe Russo cameos as Theo Broussard , a psychiatrist murdered by Zemo . Damion Poitier
, who appeared as Thanos in The Avengers before Josh Brolin was cast in that role for subsequent films , appears as one of Crossbones ' mercenaries . Production
( edit ) Development ( edit ) This is the Civil War of the Cinematic Universe , which will be greatly inspired by the `` Civil War '' of the comic universe ,
but we have a very different continuity going on ... It 's not about the secret identity thing , as much as it is about , overall , who reports to who , and who
can agree to ( an ) oversight committee . Because as of now , in ( Age of Ultron ) , there is no more security council , there is no S.H.I.E.L.D. , obviously .
</item 12>

<item 13>
Captain America: Civil War
wikipedia.org/w/index.php?title=Captain_America:_Civil_War&oldid=819487324 '' Categories : 2016 films English - language films 2010s action thriller films 2010s
adventure films 2010s psychological thriller films 2010s science fiction films 2010s superhero films 2016 3D films American 3D films American action thriller
films American films American political thriller films American psychological thriller films American science fiction action films American science fiction
thriller films American sequel films Babelsberg Studio films Captain America films Crossover films Drone films Films scored by Henry Jackman Films about revenge
Films about terrorism Films based on works by Mark Millar Films directed by Anthony and Joe Russo Films set in 1991 Films set in Berlin Films set in Bucharest
Films set in Cleveland Films set in Germany Films set in Lagos Films set in London Films set in Massachusetts Films set in New York ( state ) Films set in
Queens , New York Films set in Siberia Films set in Vienna Films set in prison Films set in a fictional African country Films shot at Pinewood Atlanta Studios
Films shot in Atlanta Films shot in Berlin Films shot in Brazil Films shot in Germany Films shot in Norway Films shot
</item 13>

<item 14>
Captain America: Civil War
Following the November 2014 hacking of Sony Pictures ' computers , emails between Sony Pictures Entertainment co-chairman Amy Pascal and president Doug Belgrad
were released stating that Marvel wanted to include Spider - Man ( whose film rights are licensed to Sony ) in the film , but talks between the studios
concerning this were believed to have broken down . However , in February 2015 , Sony Pictures and Marvel Studios reached a licensing deal for the use of Spider
- Man in an MCU film , and reports indicated that the character would indeed appear in Civil War . The Russos stated they were lobbying for months to include
the character in the film . In January 2015 , Mackie revealed that , in addition to Atlanta , filming locations would include Puerto Rico and Berlin , while the
Russo brothers confirmed that Scarlett Johansson would return in the film as Natasha Romanoff / Black Widow . Editor Jeffrey Ford , who worked on The Winter
Soldier , also signed on for Civil War . In March 2015 , Jeremy Renner was revealed to be reprising his role as Clint Barton / Hawkeye .
</item 14>

<item 15>
Captain America: Civil War
Trent Opaloch served as director of photography , while Chad Stahelski , David Leitch , and Spiro Razatos were second unit directors . In early May , Marvel
announced that Martin Freeman was cast in an unspecified role , while also reprising roles in the film would be Paul Bettany as Vision , Don Cheadle as James
Rhodes / War Machine , Paul Rudd as Scott Lang / Ant - Man , Emily VanCamp as Sharon Carter , and William Hurt as Thaddeus `` Thunderbolt '' Ross , respectively
. Samuel L. Jackson , who appeared as Nick Fury in the two previous Captain America films , said he was `` surprised '' to discover that he would not be in
Captain America : Civil War , after `` the Russo Brothers told ( him he ) was . '' Moore stated that Fury was not included `` because he did n't add anything to
the Civil War story they were telling '' , while Markus stated that they did not want him to choose any particular side because `` that 's not his place in the
universe '' .
</item 15>

<item 16>
Captain America: Civil War
Contents ( hide ) 1 Plot 2 Cast 3 Production 3.1 Development 3.2 Pre-production 3.3 Filming 3.4 Post-production 3.4. 1 Visual effects 4 Music 5 Release 5.1
Marketing 5.1. 1 Merchandise 5.2 Home media 6 Reception 6.1 Box office 6.1. 1 United States and Canada 6.1. 2 Other territories 6.2 Critical response 6.3
Accolades 7 Future 8 Notes 9 References 10 External links Plot ( edit ) In 1991 , the brainwashed super-soldier James `` Bucky '' Barnes is dispatched from a
Hydra base in Siberia to intercept an automobile carrying a case of super-soldier serum . In the present day , approximately one year after Ultron 's defeat in
the nation of Sokovia at the hands of the Avengers , Steve Rogers , Natasha Romanoff , Sam Wilson , and Wanda Maximoff stop Brock Rumlow from stealing a
biological weapon from a lab in Lagos . Rumlow blows himself up , hoping to kill Rogers .
</item 16>

<item 17>
Captain America: Civil War
It is the sequel to 2011 's Captain America : The First Avenger and 2014 's Captain America : The Winter Soldier , and the thirteenth film in the Marvel
Cinematic Universe ( MCU ) . The film is directed by Anthony and Joe Russo , with a screenplay by Christopher Markus & Stephen McFeely , and features an
ensemble cast , including Chris Evans , Robert Downey Jr. , Scarlett Johansson , Sebastian Stan , Anthony Mackie , Don Cheadle , Jeremy Renner , Chadwick
Boseman , Paul Bettany , Elizabeth Olsen , Paul Rudd , Emily VanCamp , Tom Holland , Frank Grillo , William Hurt , and Daniel Brühl . In Captain America : Civil
War , disagreement over international oversight of the Avengers fractures them into opposing factions -- one led by Steve Rogers and the other by Tony Stark .
Development of Civil War began in late 2013 when Markus and McFeely began writing the screenplay , which borrows concepts from the 2006 comic book storyline ``
Civil War '' , while also focusing on story and character elements from the previous Captain America films to conclude the trilogy .
</item 17>

<item 18>
Captain America: Civil War
falling in The Winter Soldier . The rest of the film , such as the characters , story , and tone , would be left open to the Russos ' and writers '
interpretations . Pre-production ( edit ) By October 2014 , Robert Downey Jr. had entered final negotiations to reprise his role as Tony Stark / Iron Man in the
film . Downey was added in order for the film to adapt the 2006 -- 07 `` Civil War '' comic book storyline written by Mark Millar , which pitted Iron Man
against Captain America . At the end of the month , it was confirmed that Sebastian Stan would return as Bucky Barnes / Winter Soldier . A few days later ,
Marvel revealed that the film would be titled Captain America : Civil War , confirming Downey 's appearance and announcing that Chadwick Boseman would appear in
the film as Black Panther ahead of his own solo film . Feige also confirmed that the film would be the first in the MCU 's Phase Three slate of films . Anthony
Russo stated that adapting the `` Civil War '' storyline was not always the intended storyline and direction for the film when the brothers initially signed on
to return as directors .
</item 18>

<item 19>
Captain America: Civil War
The next month , it was revealed that the film would be converted to 3D in post-production , and that Brühl would be playing Helmut Zemo . Additionally ,
Elizabeth Olsen revealed she would reprise her role in the film as Wanda Maximoff / Scarlet Witch . Filming ( edit ) Film set for Captain America : Civil War in
Downtown Atlanta Principal photography began on April 27 , 2015 , in Fayette County , Georgia at Pinewood Atlanta Studios , under the working title Sputnik .
Other filming locations in the Atlanta metropolitan area included the Buckhead district of Atlanta ; the Peachtree Christian Church in Midtown Atlanta ;
Downtown Atlanta , including an area near Philips Arena known as The Gulch , which served as the market in Lagos ; Norcross , Georgia ; Porsche 's headquarters
in Atlanta at Aerotropolis Atlanta , which served as the Avengers ' headquarters in the film ; and the Atlanta Civic Center , which served as the IFID (
Institute for Infectious Diseases ) laboratory in Lagos ; the latter 's interiors doubled as MIT , and a third part was used for a Berlin location .
</item 19>

<item 20>
Captain America: Civil War
Nominated # SQUAD Chris Evans , Robert Downey Jr. , Scarlett Johansson , Sebastian Stan , Anthony Mackie , Don Cheadle , Jeremy Renner , Chadwick Boseman
Nominated Empire Awards Best Male Newcomer Tom Holland Nominated Best Thriller Captain America : Civil War Nominated Best Costume Design Captain America : Civil
War Nominated Best Visual Effects Captain America : Civil War Nominated Saturn Awards Best Comic - to - Film Motion Picture Captain America : Civil War
Nominated Best Director Anthony and Joe Russo Nominated Best Actor Chris Evans Nominated Best Supporting Actor Chadwick Boseman Nominated Best Supporting
Actress Scarlett Johansson Nominated Best Performance by a Younger Actor Tom Holland Won Best Editing Jeffrey Ford and Matthew Schmidt Nominated Best Production
Design Owen Paterson Nominated Future ( edit ) According to Feige , Civil War is the conclusion of the Captain America trilogy that began with The First Avenger
. While it is the final standalone Captain America film in Evans ' contract with Marvel Studios , Evans stated in September 2015 that he was open to extending
his contract past Avengers : Infinity War and its sequel , the final films on his contract at the time .
</item 20>
=== END ITEM id=ae415607f0d9d3f6 ===

=== ITEM id=12efbe476b109598 ===
Gold sentences and facts:
Sentence 0:  Built in 1988 by the TOGO company, it was the fastest roller coaster in the world when it was built (taking the record from American Eagle at Six Flags Great America).
  Fact 0.0: The roller coaster was built in 1988 by the TOGO company.
  Fact 0.1: The roller coaster built by the TOGO company was the fastest roller coaster in the world when it was built.
  Fact 0.2: The roller coaster built by the TOGO company took the record for fastest roller coaster in the world from American Eagle at Six Flags Great America.
Sentence 1: TOGO (株式会社トーゴ , Kabushiki-gaisha Tōgo ) was a Japanese amusement ride company that built roller coasters, giant wheels, carousels, flumes, dark rides, sky cycles and other amusement rides.
  Fact 1.0: TOGO (株式会社トーゴ, Kabushiki-gaisha Tōgo) was a Japanese amusement ride company.
  Fact 1.1: TOGO built roller coasters.
  Fact 1.2: TOGO built giant wheels.
  Fact 1.3: TOGO built carousels.
  Fact 1.4: TOGO built flumes.
  Fact 1.5: TOGO built dark rides.
  Fact 1.6: TOGO built sky cycles.
  Fact 1.7: TOGO built other amusement rides.

Retrieved items:
<item 1>
Luna Park, Schenectady
Roughly seven decades before the Skycoaster rides that now dot various United States amusement parks, Luna/Rexford Park featured an aerial swing ride.
</item 1>

<item 2>
White Cyclone
White Cyclone (ホワイトサイクロン , Howaito Saikuron ) is a wooden roller coaster at Nagashima Spa Land in Mie Prefecture, Japan.

 At 1700 m in length, White Cyclone is the third longest wooden roller coaster in the world, and is the longest wooden roller coaster outside of the United
States.

 Despite its length, White Cyclone is still considerably shorter than the 2479 m Steel Dragon 2000, the world's longest steel roller coaster, which is also at
Nagashima Spa Land.

 In addition to being the third longest wooden roller coaster, White Cyclone is the seventh tallest wooden roller coaster in the world and the fourth tallest
wooden roller coaster outside the United States.

 A single ride on the White Cyclone costs ¥1,000 (approximately $9 USD), and the ride is restricted to those individuals above 1.3 m in height; and those
individuals under 54 years of age.
</item 2>

<item 3>
Millennium Force
Millennium Force is a steel roller coaster built by Intamin at Cedar Point amusement park in Sandusky, Ohio, United States.

 It was the fourteenth roller coaster to be built at the park since Blue Streak opened in 1964.

 Upon completion in 2000, Millennium Force broke six world records and was the world's first Giga Coaster, a roller coaster that exceeds 300 ft in height and
completes a full circuit.

 It was briefly the tallest and fastest in the world until Steel Dragon 2000 opened later the same year.

 The ride is also the third-longest roller coaster in North America after The Beast at Kings Island and Fury 325 at Carowinds.

 It was the first roller coaster to use a cable lift system rather than a traditional chain lift.

 The coaster has a 310 ft , 45-degree lift hill with a 300 ft drop and features two tunnels, three overbanked turns, and four hills.

 It has a top speed of 93 mph .
</item 3>

<item 4>
Space Mountain (Magic Kingdom)
Space Mountain is an indoor dark outer space-themed steel roller coaster at the Magic Kingdom theme park at the Walt Disney World Resort in Lake Buena Vista,
Florida.

 Opened on January 15, 1975, Space Mountain is the oldest operating roller coaster in the state of Florida, and is the original version of the iconic attraction
that has since been replicated at all of The Walt Disney Company's Magic Kingdom-style theme parks worldwide, except for the Shanghai Disneyland Resort.

 RCA helped fund Space Mountain's construction and sponsored the ride from 1975 to 1993; FedEx sponsored Space Mountain from 1994 to 2004.
</item 4>

<item 5>
Togo women's national football team
The Togo women's national football team (French: "Équipe du Togo féminine de football" ) represents the Togolese Republic in women's international football
competition since 2006.

 Togo is managed by the Fédération Togolaise de Football (FTF), the governing body of football in Togo.

 The team only played five FIFA-recognised matches, all in 2006.

 Their current manager is Paul Zoungbede.

 Togo's home stadium is the Stade de Kégué, located in Lomé.
</item 5>

<item 6>
Charles I. D. Looff
Charles I. D. Looff was an American master carver and builder of hand-carved carousels and amusement rides.

 Looff built the first carousel at Coney Island in 1876.

 During his lifetime, he built over 40 carousels, several amusements parks, numerous roller coasters and Ferris wheels, and built California's famous Santa
Monica Pier.

 He became famous for creating the unique Coney Island style of carousel carving.

 A carousel museum is located at 2500 Long Beach Blvd, Long Beach, California.
</item 6>

<item 7>
Bandit (Yomiuriland)
Bandit (バンデット , Bandetto ) is a steel roller coaster located at Yomiuriland in the city of Inagi, near Tokyo, Japan.

 Built in 1988 by the TOGO company, it was the fastest roller coaster in the world when it was built (taking the record from American Eagle at Six Flags Great
America).

 It lost the record to Magnum XL-200 at Cedar Point one year later.
</item 7>

<item 8>
Pretzel Amusement Ride Company
The Pretzel Amusement Ride Company was a famous manufacturer of pretzel dark rides. Pretzel built over 1400 pretzel rides and sold them to carnivals and parks.

 The pretzel ride was invented by Marvin Rempfer.

 Leon Cassidy was Marvin's partner in the Pretzel Amusement Ride Company.

 Both names are on the patent.

 Leon Cassidy patented the single-rail dark ride in 1928 along with Marvin Rempfer.

 The company originated in Tumbling Dam Park on the banks of Sunset Lake in Bridgeton, New Jersey.

 A rider said that ""It felt like I was turned and twisted like a Pretzel"", so the name Pretzel was chosen.

 A large heavy pretzel design was originally affixed to the front of each car to prevent the car from flipping backwards.

 In 1929, a standard Pretzel ride had five cars, 350 feet of track, and was one and a half minutes per ride.

 A pretzel ride sold for $1,200.
</item 8>

<item 9>
Giovanola
Giovanola Freres SA was one of the prominent thrill ride manufacturers in the world.

 It was well known for thrill rides and also built electrical power stations, water storage tanks, pipelines, highway bridges, and many other steel products.

 The company started out as a small metal forging shop, founded by Joseph Giovanola in 1888.

 It served as a subcontractor to Intamin supplying rides and roller coasters.

 In 1998 Giovanola started marketing directly under the name Giovanola Amusement Rides Worldwide.

 The company was based in Monthey, Switzerland.

 During its last years in business, Giovanola fashioned steel behind the scenes for companies such as Intamin and Bolliger & Mabillard.

 The company also built its own thrill rides and roller coasters from 1998 to 2001.

 Examples of Giovanola roller coasters are Goliath at Six Flags Magic Mountain, Titan at Six Flags Over Texas and Anaconda at South Africa's Gold Reef City.
</item 9>

<item 10>
Mack Rides
Mack Rides GmbH & Co KG, also known simply as Mack Rides, is a German company that designs and constructs amusement rides.

 Mack Rides in headquartered in Waldkirch, Baden-Württemberg, Germany.

 Mack Rides is one of the world's oldest amusement industry suppliers and builds all kinds of amusement devices including several types of flat rides, dark
rides, log flumes, tow boat rides and roller coasters.

 The family that owns Mack Rides also owns Europa-Park.
</item 10>

<item 11>
Primeval Whirl
Primeval Whirl is a steel wild mouse roller coaster at Disney's Animal Kingdom at the Walt Disney World Resort.

 The ride is a spinning roller coaster purchased from Reverchon Industries.

 The ride is part of Chester and Hester's Dino-Rama, which is itself part of DinoLand U.S.A. It is a roller coaster in the "Mild But Wild Thrills" category.

 It has cars that spin in circles while traveling on tracks, permitting the ride experience to vary greatly each time it is ridden.

 The ride features 13 cars, each seating up to 4 riders.
</item 11>

<item 12>
Rock 'n' Roller Coaster Starring Aerosmith
Rock 'n' Roller Coaster Starring Aerosmith is an enclosed launched steel roller coaster at Disney's Hollywood Studios at the Walt Disney World Resort and at the
Walt Disney Studios Park in Disneyland Paris (where it is called "Rock 'n' Roller Coaster avec Aerosmith").

 As the attraction's name suggests, the coaster features Aerosmith members, Steven Tyler, Joe Perry, Tom Hamilton, Joey Kramer, and Brad Whitford.
</item 12>

<item 13>
Ewe people
The Ewe people (Ewe: "Eʋeawó" , lit.

 "Ewe people"; or " Eʋedukɔ́ ", lit.

 "Ewe nation","Eʋenyigba" Eweland;) are an African ethnic group.

 They are the largest ethnic group in Togo (32%), the third largest ethnic group in Ghana (14%), and are a minority ethnic group in southern Benin, Ivory Coast
and Nigeria.

 They speak the Ewe language (Ewe: "Eʋegbe" ) which belongs to the Niger-Congo family of languages.

 They are related to other speakers of Gbe languages, such as, the Fon, Gen, Phla Phera, and the Aja people of Togo and Benin.
</item 13>

<item 14>
Anton Schwarzkopf
Anton Schwarzkopf (8 July 1924 – 30 July 2001) was a German engineer of amusement rides, and founder of the Schwarzkopf Industries Company, which built numerous
amusement rides and large roller coasters for both amusement parks and traveling funfairs.
</item 14>

<item 15>
List of roller coaster rankings
Roller coasters are amusement rides developed for amusement parks and modern theme parks.

 During the 16th and 17th centuries, rides consisting of wooden sleds that took riders down large slides made from ice were popular in Russia.

 The first roller coasters, where the train was attached to a wooden track, first appeared in France in the early 1800s.

 Although wooden roller coasters are still being produced, steel roller coasters are more common and can be found on every continent except Antarctica.
</item 15>

<item 16>
TOGO
TOGO (株式会社トーゴ , Kabushiki-gaisha Tōgo ) was a Japanese amusement ride company that built roller coasters, giant wheels, carousels, flumes, dark rides, sky
cycles and other amusement rides.
</item 16>

<item 17>
Luna Park, Schenectady
Luna Park was one of several names for an amusement park that existed in Rexford, New York, near Schenectady, from 1901 to 1933.

 In addition to Luna Park (the name given by developer/entrepreneur Frederick Ingersoll when he added rides and assumed control of Rexford Park in 1906), it was
also known as Dolle's Park (named after Fred Dolle, who bought the park from Ingersoll in 1912), Colonnade Park, Palisades Park, and (again) Rexford Park (in
1916) before the rides were dismantled in 1933.

 Constructed around the Grand View Hotel (built and opened by Jacob Rupert in 1901), the park was similar to Ingersoll's other Luna Parks in which it was a
trolley park with roller coasters, picnic pavilions, carousels, a fun house, a roller rink, a concert shell, a dance hall, a midway, a Whip, and a
shoot-the-chutes ride which presented itself at the park entrance adjacent to a station of the Van Vranken electric trolley line.
</item 17>

<item 18>
Castle Park (amusement park)
Castle Park, formerly Castle Amusement Park, is a 25-acre amusement park and family amusement center located in Riverside, California.

 The park utilizes a medieval "castle" theme and includes attractions such as a miniature golf course, arcade, and 27 amusement rides including three roller
coasters such as "Merlin's Revenge", a junior rollercoaster, "Screamin' Demon" a spinning Wild Mouse rollercoaster, and "Little Dipper", a children's
rollercoaster.

 The main "castle" themed building, houses the arcade as well as its only dark ride; "Ghost Blasters", an interactive attraction, designed by Sally Corporation,
which can also be found at other amusement parks throughout North America.

 The park was designed, built and operated by Bud Hurlbut, who designed several rides at Knott's Berry Farm.

 Castle Park is currently owned and operated by Palace Entertainment.
</item 18>

<item 19>
Bombardier Inc.
Bombardier Inc. (] ) is a multinational aerospace and transportation company based in Montreal, Quebec, Canada.

 Starting as a maker of snow machines or snowmobiles, over the years it has grown into a large manufacturer of regional airliners, business jets, mass
transportation equipment, and recreational equipment, and a provider of financial services.
</item 19>

<item 20>
Batman: Return of the Joker
Batman: Return of the Joker, known in Japan as Dynamite Batman (ダイナマイトバットマン , Dainamaito Battoman ) , is a 1991 platform video game, the follow-up to Sunsoft's
on the Nintendo Entertainment System.

 Unlike that game, which was based on the 1989 Batman film directed by Tim Burton, "Return of the Joker" is entirely self-contained and based more on the modern
comic book iteration of Batman.

 However, Batman mans the Batmobile from the 1989 film.

 A remake of "Return of the Joker", titled Batman: Revenge of the Joker, was released on the Sega Genesis by Ringler Studios in 1992.

 A Super NES version of "Revenge of the Joker" was in development, but never released.
</item 20>
=== END ITEM id=12efbe476b109598 ===
