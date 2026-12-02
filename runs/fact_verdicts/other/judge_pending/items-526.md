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

=== ITEM id=23c11d34d48deb9b ===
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
Draft lottery (1969)
`` Nonrandom Risk : The 1970 Draft Lottery '' . Journal of Statistics Education 5.2 ( 1997 ) . -- The online edition includes instructions for getting the data
online and a lesson plan for statistics class using the 1970 and 1971 draft lottery data . ^ Jump up to : `` The Vietnam Lotteries '' . Selective Service System
. June 18 , 2009 . Archived from the original on October 6 , 2012 . Jump up ^ Henk Tijms . `` Understanding Probability '' . Cambridge University Press . p. 101
. ^ Jump up to : `` Vietnam War - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^ Chambers , John W. ( 1999 ) . The Oxford
Companion to American Military History . Oxford University Press . p. 180 . ISBN 0 - 19 - 507198 - 0 . Jump up ^ 91st U.S. Congress .
</item 1>

<item 2>
Draft lottery (1969)
The North and the South began armed conflict against one another until the battle of Dien Bien Phu in 1954 ended with the Viet Minh forces as the victor .
Afterwards at the Geneva conference Vietnam was split along the 17th latitude . There was supposed to be a reunification election in 1956 but another leader
took over the South . Ngo Dinh Diem took over leadership from Emperor Bao Dai who took a very hard stance against communism . In other parts of the world , the
Cold War was intensifying between Soviet Russia and the United States . The U.S. was becoming more rigid in its policies with the communist allies of Russia .
President Dwight D. Eisenhower started supporting the South Vietnamese who were also against the communist north . The U.S. begun training and equipping Diem 's
forces with weapons . Conflicts between communist sympathizers began occurring in the South . At the time , the U.S. had only committed around 800 personnel to
train and outfit the South Vietnamese .
</item 2>

<item 3>
Draft lottery (1969)
Last modified 2009 - 03 - 24 . Confirmed 2011 - 05 - 26 . -- contemporary news stories , images of Official Orders ( call to physical exam , call to report ) ,
lottery results , Draft Board classifications , Vietnam troop levels , induction statistics 1917 -- 73 . David Lane ( 2003 ) . Introduction to Graphs : Clearing
Up the Draft with Graphs . Connexions. 18 July 2003 . Confirmed 2011 - 05 - 26 . -- list of draft ranks , additional analysis . Selective Service System ( 2009
) . The Vietnam Lotteries . SSS : History and Records . Last updated 2015 - 09 - 19 . Norton Starr ( 1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
Journal of Statistics Education 5.2 ( 1997 ) . Confirmed 2011 - 05 - 26 . -- The online edition includes instructions for getting the data online and a lesson
plan for statistics class using the 1970 and 1971 draft lottery data .
</item 3>

<item 4>
Draft lottery (1969)
Due to the heavy demand for military personnel , the United States required more than what the regular military could provide , causing the acceleration of the
draft . Between 1965 and 1972 the draft provided 2,215,000 service members to the U.S. military . Previously in the United States , during the War of 1812 ,
President Madison established a commission to recommend the best ways to raise military manpower ; to keep the draft or to institute a volunteer army . After
much debate within the Nixon administration and Congress , it was decided that an all - volunteer force was affordable , feasible , and would enhance the nation
's security . President Richard Nixon issued an executive order prescribing regulations for random selection by the United States Selective Service on November
26 , 1969 . In the 1960s anti-war movements started to occur in the U.S. , mainly among those on college campuses and in more leftist circles , especially those
who embraced the `` hippie '' lifestyle . College students were entitled to a deferment ( 2 - S status ) but were subject to the draft if they dropped out or
graduated . In 1967 , the number of U.S.
</item 4>

<item 5>
Draft lottery (1969)
Jump up ^ 91st U.S. Congress . `` AN ACT To amend the Military Selective Service Act of 1967 ... '' ( pdf ) . United States Government Printing Office . ( Pub.
L. 91 -- 124 , 83 Stat. 220 , enacted November 26 , 1969 ) Jump up ^ Peters , Gerhard ; Woolley , John T. `` Richard Nixon : `` Executive Order 11497 - Amending
the Selective Service Regulations to Prescribe Random Selection , '' November 26 , 1969 `` . The American Presidency Project . University of California - Santa
Barbara . ^ Jump up to : `` Vietnam War Protests - Vietnam War - HISTORY.com '' . HISTORY.com . Retrieved 2017 - 12 - 05 . Jump up ^
https://www.nytimes.com/1984/09/02/us/college-enrollment-linked-to-vietnam-war.html , https://timesmachine.nytimes.com/timesmachine/1967/03/19/107186611.pdf
Jump up ^ Fisher , Anthony C. ( 1969 ) .
</item 5>

<item 6>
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
</item 6>

<item 7>
Draft lottery (1969)
Draft lottery ( 1969 ) - wikipedia Draft lottery ( 1969 ) Jump to : navigation , search This article includes a list of references , but its sources remain
unclear because it has insufficient inline citations . Please help to improve this article by introducing more precise citations . ( October 2017 ) ( Learn how
and when to remove this template message ) Representative Alexander Pirnie ( R - NY ) drawing the first number . On December 1 , 1969 , the Selective Service
System of the United States conducted two lotteries to determine the order of call to military service in the Vietnam War for men born from 1944 to 1950 . These
lotteries occurred during a period of conscription from just before World War II to 1973 . It was the first time a lottery system had been used to select men
for military service since 1942 . The lottery numbers assigned in December 1969 were used during calendar year 1970 both to call for induction and to call for
physical examination , a preliminary call covering more men .
</item 7>

<item 8>
Gerald Ford
forces . The accords had been negotiated by United States National Security Advisor Kissinger and North Vietnamese politburo member Lê Đức Thọ . South
Vietnamese President Nguyen Van Thieu was not involved in the final negotiations , and publicly criticized the proposed agreement . However , anti-war pressures
within the United States forced Nixon and Kissinger to pressure Thieu to sign the agreement and enable the withdrawal of American forces . In multiple letters
to the South Vietnamese president , Nixon had promised that the United States would defend Thieu 's government , should the North Vietnamese violate the accords
. In December 1974 , months after Ford took office , North Vietnamese forces invaded the province of Phuoc Long . General Trần Văn Trà sought to gauge any South
Vietnamese or American response to the invasion , as well as to solve logistical issues , before proceeding with the invasion . As North Vietnamese forces
advanced , Ford requested Congress approve a $722 million aid package for South Vietnam , funds that had been promised by the Nixon administration . Congress
voted against the proposal by a wide margin . Senator Jacob K. Javits offered `` ... large sums for evacuation , but not one nickel for military aid '' .
</item 8>

<item 9>
Draft lottery (1969)
The draft numbers issued in 1972 were never used the next year to call for induction into service , because the last call was December 7 and authority to induct
expired on June 30 , 1973 . The 1972 to 1975 lottery numbers were used to call some men born 1953 to 1956 for physical exams . The highest number called for a
physical was 215 ( for tables 1970 through 1976 ) . Origins and consequences ( edit ) The reason for the 1969 draft was to add personnel to a war to stop the
spread of communism in Vietnam . After World War II , Japan left Vietnamese Emperor Bao Dai in command . Ho Chi Minh , another Vietnamese leader , saw this as
an opportunity to strike and took over Hanoi . Ho Chi Minh then set up the Democratic Republic of Vietnam . Emperor Bo , in the South , set up the Vietnam State
with Saigon as the capital . Ho Chi Minh was basing his political structure off of the communist states such as Russia while Emperor Bao Dai in the south wanted
a Vietnam that was modeled after the west , like the United States .
</item 9>

<item 10>
Draft lottery (1969)
New York Times . p. 66 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Draft_lottery_(1969)&oldid=836891138 '' Categories : Vietnam War
Conscription in the United States 1969 in military history 1969 in the United States 1969 establishments in the United States 1973 disestablishments in the
United States Lotteries Hidden categories : Articles lacking in - text citations from October 2017 All articles lacking in - text citations All pages needing
factual verification Wikipedia articles needing factual verification from March 2010 All articles with unsourced statements Articles with unsourced statements
from December 2009 Talk Contents About Wikipedia Add links This page was last edited on 17 April 2018 , at 13 : 36 . About Wikipedia
</item 10>

<item 11>
Draft lottery (1969)
In 1967 , the number of U.S. military personnel in Vietnam was around 500,000 . The war was costing the U.S. $25 billion a year , and many of the young men
drafted were being sent to a war they wanted no part of . Martin Luther King Jr. also started to support the anti-war movement on the grounds of it being
immoral and the amount of African Americans that were being killed . November 15 , 1969 marked the largest anti war movement in the history of the United States
. This protest featured many anti-war political speakers and popular singers of the time . Many people at the time saw Richard Nixon as a liar ; when he took
office , he claimed that he would begin troop withdrawals from Vietnam immediately . After ten months of being in office , the president had yet to start
withdrawals , anyone and the people felt lied to . Later , president Nixon claimed to have been watching sports as the anti-war demonstration took place outside
the White House . The 1970s were a time of turmoil in the United States , beginning with the civil rights movement which set the standards for practices by the
anti-war movement .
</item 11>

<item 12>
Draft lottery (1969)
had only committed around 800 personnel to train and outfit the South Vietnamese . In 1961 , the John F. Kennedy administration started working under the ``
Domino Theory , '' which stated that if South Vietnam was to fall to the North , then other places in southeast Asia were to become vulnerable to the communists
as well . This caused President Kennedy to begin sending additional American soldiers to Vietnam . By 1962 , there were around 9,000 personnel in Vietnam . In
1963 , a coup was organized by South Vietnamese generals which resulted in the death of Diem . President Lyndon B. Johnson increased U.S. personnel in Vietnam
due to the political instability in the country . In August 1964 , two U.S. warships were attacked by North Vietnamese torpedo boats . Johnson issued an attack
order against North Vietnam , and Congress passed a motion which gave him more authority over military decisions . In 1965 , President Johnson had sent 82,000
troops to Vietnam , and his officials wanted another 175,000 .
</item 12>

<item 13>
Draft lottery (1969)
Present day use ( edit ) The military draft method used back in the 1950s and 1960s involved using dates and numbers mixed randomly and then drawn to decide who
would go to war . In the present - day , not much has changed on how the draft would be conducted if it was ever needed . The Selective Service Committee who
presides over the draft procedures still have a large tumbler that holds all the number and dates that will be drawn to select candidates and the only thing
that seems to have changed between the method of the past and the present one is that instead of using pieces of paper in blue capsules the SSC now uses ping
pong balls with the dates and numbers on them . References ( edit ) Jump up ^ Selective Service System . `` 1970 Draft Lottery Results drawn December 1 , 1969
sorted by date '' . Archived from the original on 15 September 2012 . Retrieved 26 May 2012 . See also sorted by numeric order . ^ Jump up to : Norton Starr (
1997 ) . `` Nonrandom Risk : The 1970 Draft Lottery '' .
</item 13>

<item 14>
Draft lottery (1969)
Others left the country , commonly moving to Canada . The number of American citizens who moved to Canada during the Vietnam war because of the draft is
estimated to be around 125,000 ; it is believed that about half returned to the United States after the Nixon era ( when the war was also over ) ( 1975 ) .
Modification ( edit ) Lottery procedure was improved the next year although public discontent continued to grow until `` authority to induct expired on June 30
, 1973 '' . In 1970 , covering 1951 birthdates for use during 1971 ( sometimes called the 1971 draft ) , scientists at the National Bureau of Standards prepared
78 random permutations of the numbers 1 to 366 using random numbers selected from published tables . From the 78 permutations , 25 were selected at random and
transcribed to calendars using 1 = January 1 , 2 = January 2 , ... 365 = December 31 . Those calendars were sealed in envelopes. 25 more permutations were
selected and sealed in 25 more envelopes without transcription to calendars . The two sets of 25 envelopes were furnished to the Selective Service System .
</item 14>

<item 15>
Draft lottery (1969)
( 1969 ) . `` The Cost of the Draft and the Cost of Ending the Draft '' . American Economic Review . 59 ( 3 ) . Jump up ^ Ifill , Gwen ( 13 February 1992 ) . ``
THE 1992 CAMPAIGN : New Hampshire ; Clinton Thanked Colonel in ' 69 For ' Saving Me From the Draft ' '' -- via NYTimes.com . ^ Jump up to : Rosenblatt , J.R. ;
Filliben , J.J. ( 1971 ) . `` Randomization and the Draft Lottery '' . Science . 171 : 306 -- 08 . doi : 10.1126 / science. 171.3968. 306 . Jump up ^ `` How the
U.S. Draft Works '' . HowStuffWorks. 2001 - 10 - 18 . Retrieved 2017 - 12 - 05 . External links ( edit ) Landscaper.net ( 2009 ) . The Military Draft and 1969
Draft Lottery for the Vietnam War . Last modified 2009 - 03 - 24 .
</item 15>

<item 16>
Gerald Ford
President Thieu resigned on April 21 , 1975 , publicly blaming the lack of support from the United States for the fall of his country . Two days later , on
April 23 , Ford gave a speech at Tulane University . In that speech , he announced that the Vietnam War was over `` ... as far as America is concerned '' . The
announcement was met with thunderous applause . South Vietnamese refugees arrive on a U.S. Navy vessel during Operation Frequent Wind 1,373 U.S. citizens and
5,595 Vietnamese and third country nationals were evacuated from the South Vietnamese capital of Saigon during Operation Frequent Wind . In that operation ,
military and Air America helicopters took evacuees to U.S. Navy ships off - shore during an approximately 24 - hour period on April 29 to 30 , 1975 ,
immediately preceding the fall of Saigon . During the operation , so many South Vietnamese helicopters landed on the vessels taking the evacuees that some were
pushed overboard to make room for more people .
</item 16>

<item 17>
Draft lottery (1969)
The two sets of 25 envelopes were furnished to the Selective Service System . On June 2 , an official picked two envelopes , thus one calendar and one raw
permutation . The 365 birthdates ( for 1951 ) were written down , placed in capsules , and put in a drum in the order dictated by the selected calendar .
Similarly , the numbers from 1 to 365 were written down and placed into capsules in the order dictated by the raw permutation . On July 1 , the drawing date ,
one drum was rotated for an hour and the other for a half - hour ( its rotating mechanism failed ) . Pairs of capsules were then drawn , one from each drum ,
one with a 1951 birthdate and one with a number 1 to 366 . The first date and number drawn were September 16 and 139 , so all men born September 16 , 1951 ,
were assigned draft number 139 . The 11th draws were the date July 9 and the number 1 , so men born July 9 were assigned draft number 1 and drafted first .
</item 17>

<item 18>
Gerald Ford
Other helicopters , having nowhere to land , were deliberately crash landed into the sea after dropping off their passengers , close to the ships , their pilots
bailing out at the last moment to be picked up by rescue boats . Many of the Vietnamese evacuees were allowed to enter the United States under the Indochina
Migration and Refugee Assistance Act . The 1975 Act appropriated $455 million toward the costs of assisting the settlement of Indochinese refugees . In all ,
130,000 Vietnamese refugees came to the United States in 1975 . Thousands more escaped in the years that followed . Mayaguez and Panmunjom ( edit ) North
Vietnam 's victory over the South led to a considerable shift in the political winds in Asia , and Ford administration officials worried about a consequent loss
of U.S. influence there . The administration proved it was willing to respond forcefully to challenges to its interests in the region on two occasions , once
when Khmer Rouge forces seized an American ship in international waters and again when American military officers were killed in the demilitarized zone ( DMZ )
between North and South Korea . The first crisis was the Mayaguez incident .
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
=== END ITEM id=23c11d34d48deb9b ===

=== ITEM id=73cc60292c3d60a1 ===
Gold sentences and facts:
Sentence 0:  He received an excellent education in both Arabic and Greek, having studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.
  Fact 0.0: He received an excellent education in Arabic.
  Fact 0.1: He received an excellent education in Greek.
  Fact 0.2: He studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.
Sentence 1: Abul ʿAla Al-Maʿarri (Arabic أبو العلاء المعري "Abū al-ʿAlāʾ al-Maʿarrī ", full name أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري "Abū al-ʿAlāʾ Aḥmad ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī "; December 973 – May 1057) was a blind Arab philosopher, poet, and writer.
  Fact 1.0: Abul ʿAla Al-Maʿarri's Arabic name is أبو العلاء المعري (Abū al-ʿAlāʾ al-Maʿarrī).
  Fact 1.1: Abul ʿAla Al-Maʿarri's full name is أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري (Abū al-ʿAlāʾ Aḥmad ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī).
  Fact 1.2: Abul ʿAla Al-Maʿarri was born in December 973.
  Fact 1.3: Abul ʿAla Al-Maʿarri died in May 1057.
  Fact 1.4: Abul ʿAla Al-Maʿarri was blind.
  Fact 1.5: Abul ʿAla Al-Maʿarri was an Arab philosopher.
  Fact 1.6: Abul ʿAla Al-Maʿarri was an Arab poet.
  Fact 1.7: Abul ʿAla Al-Maʿarri was an Arab writer.

Retrieved items:
<item 1>
Mohammed al-Hazmiri
Abu Abd Allah Mohammed ibn Mohammed ibn Abd Allah ibn Tijillat al-Hazmiri al-Marrakushi (born in Nafis, near Aghmat fl.

 1320) was a Moroccan writer of the 14th century, member of the zawiyya Hazmiriyya and author of "Itimid al-aynayn wa-nushat an-nazir in fi manaqib al-ahawayn
Abi Zayd wa-Abi Abd Allah al-Hazmiryyayn".

 This work, written in the beginning of the 14th century, during the reign of the Merinid dynasty is about the Hazmiri saints of Aghmat, father Abd al-Karim,
the founder of the aforesaid zawiyya, his wife (passim) and their two sons.
</item 1>

<item 2>
Al-Mutanabbi
Abu at-Tayyib Ahmad bin Al-Husayn al-Mutanabbi al-Kindi (Arabic: أبو الطيب أحمد بن الحسين المتنبّي الكندي‎ , "Abū ṭ-Ṭayyib ʾAḥmad bin al-Ḥusayn al-Muṫanabbī
al-Kindī " ‎ ) (915 – 23 September 965 CE) was an Arab poet.

 He is considered as one of the greatest poets in the Arabic language and is the most prominent and most influential poet in the Arab world and much of his work
has been translated into over 20 languages worldwide.

 Much of his poetry revolves around praising the kings he visited during his lifetime.

 Some consider his 326 poems to be a great representation of his life story.

 He started writing poetry when he was nine years old.

 He is well known for his sharp intelligence and wittiness.

 Al-Mutanabbi had a great pride in himself through his poetry.
</item 2>

<item 3>
Al-Maʿarri
Abul ʿAla Al-Maʿarri (Arabic أبو العلاء المعري "Abū al-ʿAlāʾ al-Maʿarrī ", full name أبو العلاء أحمد بن عبد الله بن سليمان التنوخي المعري "Abū al-ʿAlāʾ Aḥmad
ibn ʿAbd Allāh ibn Sulaimān al-Tanūẖī al-Maʿarrī "; December 973 – May 1057) was a blind Arab philosopher, poet, and writer.

 Al-Maʿarri held and expressed an irreligious world view which was met with controversy, but in spite of it, he is regarded as one of the greatest classical
Arabic poets.
</item 3>

<item 4>
Ovamir Anjum
Ovamir Anjum is the Imam Khattab Chair of Islamic Studies at the Department of Philosophy, University of Toledo.

 He studies the connections between theology, ethics, politics, and law in classical and medieval Islam, with a subfocus on its comparisons with western
thought.

 Related fields of study include Islamic philosophy and Sufism.
</item 4>

<item 5>
Al-Mutanabbi
Al-Mutanabbi had a great pride in himself through his poetry.

 Among the topics he discussed were courage, the philosophy of life, and the description of battles.

 Many of his poems were and still are widely spread in today's Arab world and are considered to be proverbial.
</item 5>

<item 6>
Naguib Mahfouz
Naguib Mahfouz (Arabic: نجيب محفوظ‎ ‎ "Nagīb Maḥfūẓ ", ] ; December 11, 1911 – August 30, 2006) was an Egyptian writer who won the 1988 Nobel Prize for
Literature.

 He is regarded as one of the first contemporary writers of Arabic literature, along with Tawfiq el-Hakim, to explore themes of existentialism.

 He published 34 novels, over 350 short stories, dozens of movie scripts, and five plays over a 70-year career.

 Many of his works have been made into Egyptian and foreign films.
</item 6>

<item 7>
Muhammad ibn Ali ibn Abdallah
Muhammad ibn Ali ibn Abdallah or Muhammad al-Imâm was the son of Ali ibn Abd Allah ibn al-Abbas and great-grandson of al-‘Abbas ibn ‘Abd al-Muttalib, the uncle
of the Islamic prophet, Muhammad.

 He was born in Humaima in Palestine, and was the progenitor of the Abbasid dynasty.
</item 7>

<item 8>
A Hidden Treasure
Hidden Treasure (Arabic: کنزاً مخفیاً‎ ‎ ) is a Hadith Qudsi that has a very prominent role in Islamic mysticism and Islamic philosophy.
</item 8>

<item 9>
Abd Allah Siraj
‘Abd Allāh ibn ‘Abd ar-Raḥman Sirāj (Arabic: عبد الله بن عبد الرحمن سراج‎ ‎ ) was an Arab politician and Islamic scholar who held various posts in the Kingdom
of Hejaz and later the Emirate of Transjordan, including the office of Prime Minister of both countries.

 Born in Mecca, he graduated from Madrasah as-Sawlatiyah and later al-Azhar University in Cairo.

 In 1907 he was appointed Mufti of the Hanafis in Mecca by Sharif Ali Abd Allah.

 He was elected to represent Mecca in the Ottoman parliament in 1908, though he resigned before he ever served.

 After Sharif Husayn declared independence from the Ottoman Empire in 1916, he appointed Siraj as Chief Justice and Deputy Prime Minister of the Hejaz
government.

 Siraj served as acting Prime Minister in lieu of Emir Ali until 1918.
</item 9>

<item 10>
Shaykh Muhammad ibn Thaleb
Muhammad ibn Thalib ibn Abd Allah ibn Ni`mat Allah ibn Sadr ad-Din ibn Shaykh Baha' ad-Din ash-Shirazi (Arabic: محمد ابن طالب عبدالله ابن نعمات الله ابن صدر
الدين ابن شيخ بهاءالدين الشيرازي‎ ‎ ) was a 15th-century Persian physician from Shiraz, Iran.
</item 10>

<item 11>
Umar Ibn Abi Rabi'ah
'Umar ibn Abi Rabi'ah al-Makhzumi (November 644, Mecca – 712/719, Mecca, full name: Abū ’l-Khattāb Omar Ibn Abd Allah Ibn Abi Rabia Ibn al-Moghaira Ibn Abd
Allah Ibn Omar Ibn Makhzūm Ibn Yakaza Ibn Murra al-Makhzūmi) was an Arabic poet.

 He was born into a wealthy family of the Quraish tribe of Mecca, his father being Abd Allah and his mother Asmā bint Mukharriba.

 He was characterised by the biographer Ibn Khallikan as 'the best poet ever produced by the tribe of Koraish'.
</item 11>

<item 12>
Frances Liardet
Frances E. Liardet is a writer and translator of Arabic literature.

 She studied Creative Writing at the University of East Anglia.

 She has translated several book-length works, including two books by the modernist Egyptian writer Edwar al-Kharrat and one by Nobel Prize winner Naguib
Mahfouz.
</item 12>

<item 13>
Abd Allah ibn al-Fadl
Little is known of his life, apart from what can be gleaned from manuscripts of his texts.

 He was a deacon and the grandson of a bishop.

 He received an excellent education in both Arabic and Greek, having studied Arabic grammar with the famous poet Abul ʿAla Al-Maʿarri.

 Several of his works and translations were commissioned by notables from Antioch and neighbouring cities in Muslim territory.
</item 13>

<item 14>
Abd Allah ibn Abbas
Abd Allah ibn Abbas (Arabic: عبد الله ابن عباس‎ ‎ ) or ′Abd Allah ibn al-′Abbas otherwise called (Ibn Abbas; Al-Habr; Al-Bahr; The Doctor; The Sea) was born c.
619 CE.

 He was the son of Al-‘Abbas ibn ‘Abd al-Muttalib, an uncle of the Islamic prophet Muhammad, and a nephew of the Maymunah bint al-Harith, who later became
Muhammad's wife.

 He was one of Muhammad's cousins and one of the early Qur'an scholars.
</item 14>

<item 15>
Abdal
Abdāl ("lit": substitutes, but which can also mean "generous" ["karīm"] and "noble" ["sharīf"]) is a term used in Islamic metaphysics and Islamic mysticism,
both Sunni and Shiite, to refer to a particularly important group of God's saints.

 In the tradition of Sunni Islam in particular, the concept attained an especially important position in the writings of the Sunni mystics and theologians,
whence it appears in the works of Sunni authorities as diverse as Abu Talib al-Makki (d. 956), Ali Hujwiri (d. 1072), Ibn Asakir (d. 1076), Khwaja Abdullah
Ansari (d. 1088), and Ibn Khaldun (d. 1406).
</item 15>

<item 16>
Ibn al-Khatib
Lisan ad-Din ibn al-Khatib (Born 16 November 1313, Loja– died 1374, Fes, Morocco) (Full name Muhammad ibn Abd Allah ibn Said ibn Ali ibn Ahmad al-Salmani) was a
Moroccan Arab polymath poet, writer, historian, philosopher, physician and politician from Emirate of Granada.

 Some of his poems decorate the walls of the Alhambra in Granada.
</item 16>

<item 17>
Eenasul Fateh
Eenasul Fateh (Bengali: ঈনাসুল ফাতেহ ; born 3 April 1959), also known by his stage name Aladin, is a Bangladeshi-British cultural practitioner, magician, live
artist and former international management consultant.
</item 17>

<item 18>
Da'ud Abu al-Fadl
Da'ud Abu al-Fadl (1161–1242) was a Karaite Jewish physician who lived in the Ayyubid Egypt in the twelfth century CE.

 He born in Cairo in 1161 and died there about 1242.

 Having studied medicine under the Jewish physician Hibat Allah ibn Jami, and under Abu al-Fafa'il ibn Naqid, he became the court physician of the sultan
al-Malik al-'Adil Abu Bakr ibn Ayyub, the brother and successor of Saladin.

 He was also chief professor at the al-Nasiri Hospital at Cairo, where he had a great many pupils, among them being the historian ibn Abi Usaibiyyah.

 The latter declared that Abu al-Fadl was the most skillful physician of the time and that his success in curing the sick was miraculous.

 Abu al-Fadl was the author of an Arabic pharmacopoeia in twelve chapters, entitled "Aḳrabadhin", and treating chiefly of antidotes.
</item 18>

<item 19>
Antarah ibn Shaddad
Antarah ibn Shaddad (Arabic: عنترة بن شداد العبسي‎ ‎ , "ʿAntarah ibn Shaddād al-ʿAbsī";  525–608), also known as ʿAntar, was a pre-Islamic Arab knight and poet,
famous for both his poetry and his adventurous life.

 His chief poem forms part of the "Mu'allaqāt", the collection of seven "hanging odes" legendarily said to have been suspended in the Kaaba.

 The account of his life forms the basis of a long and extravagant romance.
</item 19>

<item 20>
Dawud Tai
Abu Solaiman Dawud ibn Nosair al-Ta’i, usually referred to as Dawud Tai, (died between 777 and 782) was a Islamic scholar and Sufi mystic.

 His disciples included many influential personalities of Islamic mysticism, e.g., Maruf Karkhi and Ahmad al-Buni.
</item 20>
=== END ITEM id=73cc60292c3d60a1 ===

=== ITEM id=9274b23b5aa6d5dd ===
Gold sentences and facts:
Sentence 0: The Compromise of 1877 was an informal , unwritten deal that settled the intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina , Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient .
  Fact 0.0: The Compromise of 1877 was an informal, unwritten deal.
  Fact 0.1: The Compromise of 1877 settled the intensely disputed 1876 U.S. presidential election.
  Fact 0.2: The Compromise resulted in the United States federal government pulling the last troops out of the South.
  Fact 0.3: The Compromise formally ended the Reconstruction Era.
  Fact 0.4: Through the Compromise, Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden.
  Fact 0.5: The White House was awarded to Hayes on the understanding that Hayes would remove the federal troops.
  Fact 0.6: The federal troops' support was essential for the survival of Republican state governments in South Carolina, Florida and Louisiana.
  Fact 0.7: The compromise involved Democrats who controlled the House of Representatives.
  Fact 0.8: The compromise involved the Democrats allowing the decision of the Electoral Commission to take effect.
  Fact 0.9: The outgoing president, Republican Ulysses S. Grant, removed the soldiers from Florida.
  Fact 0.10: As president, Rutherford B. Hayes removed the remaining troops from South Carolina.
  Fact 0.11: As president, Rutherford B. Hayes removed the remaining troops from Louisiana.
  Fact 0.12: When the troops left, many white Republicans also left.
  Fact 0.13: When the troops left, the 'Redeemer' Democrats took control.
  Fact 0.14: The 'Redeemer' Democrats already dominated other state governments in the South.
  Fact 0.15: What was exactly agreed in the Compromise of 1877 is somewhat contested.
  Fact 0.16: The documentation of the Compromise of 1877 is insufficient.

Retrieved items:
<item 1>
Connecticut Compromise
Then Oliver Ellsworth , a leading proponent of the Connecticut Compromise , supported their motion , and the Convention adopted the Compromise . Since the
Convention had early acquiesced in the Virginia Plan 's proposal that senators have long terms , restoring that Plan 's vision of individually powerful senators
stopped the Senate from becoming a strong safeguard of federalism . State governments lost their direct say in Congress 's decisions to make national laws . As
the personally influential senators received terms much longer than the state legislators who elected them , they became substantially independent . The
compromise continued to serve the self - interests of small - state political leaders , who were assured of access to more seats in the Senate than they might
otherwise have obtained . Aftermath ( edit ) Senate representation was explicitly protected in Article Five of the United States Constitution : ... no state ,
without its consent , shall be deprived of its equal suffrage in the Senate . This agreement allowed deliberations to continue and thus led to the Three -
Fifths Compromise , which further complicated the issue of popular representation in the House .
</item 1>

<item 2>
Connecticut Compromise
Connecticut Compromise - wikipedia Connecticut Compromise Jump to : navigation , search This article is about the agreement sometimes referred to as the Great
Compromise . For the song by John Prine , see The Great Compromise ( song ) . The Connecticut Compromise ( also known as the Great Compromise of 1787 or Sherman
Compromise ) was an agreement that large and small states reached during the Constitutional Convention of 1787 that in part defined the legislative structure
and representation that each state would have under the United States Constitution . It retained the bicameral legislature as proposed by Roger Sherman , along
with proportional representation of the states in the lower house , but required the upper house to be weighted equally between the states . Each state would
have two representatives in the upper house . Contents ( hide ) 1 Context 2 The Compromise 3 Aftermath 4 See also 5 References Context ( edit ) On May 29 , 1787
, Edmund Randolph of the Virginia delegation proposed the creation of a bicameral legislature . Under his proposal , membership in both houses would be
allocated to each state proportional to its population ; however , candidates for the lower house would be nominated and elected by the people of each state .
</item 2>

<item 3>
Compromise of 1877
( Registration required ( help ) ) . Polakoff , Keith Ian . The Politics of Inertia : The Election of 1876 and the End of Reconstruction ( 1973 ) Riddleberger ,
Patrick W. ( 1960 ) . `` The Radicals ' Abandonment of the Negro During Reconstruction '' . The Journal of Negro History . 45 ( 2 ) : 88 -- 102 . doi : 10.2307
/ 2716572 . JSTOR 2716572 -- via JSTOR . Simpson , Brooks D. `` Ulysses S. Grant and the Electoral Crisis of 1876 - 1877 , '' Hayes Historical Journal ( 1992 )
11 # 2 pp 5 -- 22 . Woodward , C. Vann ( 1951 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Oxford University Press .
External links ( edit ) Samueltilden.com : History of Samuel J. Tilden website Rbhayes.org : R.B.
</item 3>

<item 4>
Compromise of 1877
References ( edit ) Jump up ^ Michael Les Benedict , `` Southern Democrats in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal
of Southern History ( 1980 ) : 489 - 524 . in JSTOR Jump up ^ Jones , Stephen A. ; Freedman , Eric ( 2011 ) . Presidents and Black America . CQ Press . p. 218 .
ISBN 9781608710089 . In an eleventh - hour compromise between party leaders - considered the `` Great Betrayal '' by many blacks and southern Republicans ...
Jump up ^ Woodward , C. Vann ( 1966 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Boston : Little , Brown and Company . pp.
169 -- 171 . Jump up ^ Donald Richard Deskins ; Hanes Walton ; Sherman C. Puckett ( 2010 ) . Presidential Elections , 1789 - 2008 : County , State , and
National Mapping of Election Data . U of Michigan Press . p. 211 .
</item 4>

<item 5>
Compromise of 1877
The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina
and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other
state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient . Black Republicans felt betrayed as they
lost power and were subject to discrimination and harassment to suppress their voting . by 1905 most black men were effectively disenfranchised by state
legislatures in every southern state . Contents ( hide ) 1 Terms of compromise 2 Results 3 Interpretations 4 References 5 Further reading 6 External links Terms
of compromise ( edit ) The compromise essentially stated that Southern Democrats would acknowledge Hayes as president , but only on the understanding that
Republicans would meet certain demands . The following elements are generally said to be the points of the compromise : The removal of all U.S. military forces
from the former Confederate states . At the time , U.S.
</item 5>

<item 6>
Compromise of 1877
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 6>

<item 7>
Compromise of 1877
They met secretly at Wormley 's Hotel in Washington to forge a compromise with aid to internal improvements : bridges , canals and railroads wanted by the South
. But Peskin notes that no serious federal effort was made after Hayes took office to fund a railroad or provide other federal aid for improvements . An
opposing interest group representing the Southern Pacific actually thwarted Scott 's proposed Texas and Pacific scheme , and ultimately ran its own line to New
Orleans . Some historians , such as Allan Peskin , argue that the assurances offered to some Southern Democrats to prevent a filibuster were not a compromise
but a foregone conclusion , as Tilden did not command sufficient support . Peskin admits that Woodward 's interpretation had become almost universally accepted
in the nearly quarter century since he had published it . As not all terms of the agreement were met , Peskin believes there was really no deal between the
North and South in 1877 . He also suggests that Northern Democrats were more significant in quashing the filibuster than those from the South . For instance ,
Samuel J. Randall ( D - Pennsylvania ) was Speaker of the House and prevented the filibuster .
</item 7>

<item 8>
Uncle Tom's Cabin
Constitution Reconstruction amendments 13th Amendment 14th Amendment 15th Amendment Reconstruction Alabama Claims Brooks -- Baxter War Carpetbaggers Colfax Riot
of 1873 Eufaula Riot of 1874 Freedmen 's Bureau Freedman 's Savings Bank Impeachment of Andrew Johnson Kirk - Holden War Knights of the White Camelia Ku Klux
Klan Memphis Riot of 1866 Meridian Riot of 1871 New Orleans Riot of 1866 Pulaski ( Tennessee ) Riot of 1867 Reconstruction acts Habeas Corpus Act 1867
Enforcement Act of 1870 Enforcement Act of February 1871 Enforcement Act of April 1871 Reconstruction treaties Indian Council at Fort Smith Red Shirts Redeemers
Confederate refugees Confederados Scalawags South Carolina riots of 1876 Southern Claims Commission Homestead acts Southern Homestead Act of 1866 Timber Culture
Act of 1873 White League post-Reconstruction Commemoration Centennial Civil War Discovery Trail Civil War Roundtables Civil War Trails Program Civil War Trust
Confederate History Month Confederate monuments and memorials Historical reenactment Robert E.
</item 8>

<item 9>
Compromise of 1877
Downs explores how Mexicanization was roundly rejected and stability was achieved . Whatever deals may or may not have taken place on the side , in formal legal
terms , the election of 1876 was not decided by such acts , but by the official vote of Congress to accept the recommendations of the Electoral Commission they
themselves had set up as a way out of the election impasse . The expectation in setting up the committee had been that its decisions would be accepted by
Congress . It was only when certain Democrats disagreed with the commission 's decisions in favor of Hayes that this arrangement was jeopardized . This
Democratic group threatened a filibuster ( opposed by Republicans and Congressional Democratic leadership as well ) that would prevent the agreed - upon vote
from taking place . Discussions of the points in the alleged compromise were related to persuading key Democrats against accepting a filibuster . The very
threat of a filibuster -- a measure used by a minority to prevent a vote -- indicates that there were already sufficient votes for accepting the commission 's
recommendations .
</item 9>

<item 10>
Compromise of 1877
He was more interested in ensuring that the Radical state government in Louisiana was abandoned than in any southern railroad . Vincent DeSantis argues that the
Republican Party abandoned Southern blacks to the rule of the racist Democratic Party in order to gain the support of Democrats for Hayes ' presidency . In any
case , Reconstruction ended . The dominance of the Democratic Party in the South was cemented with the ascent of the `` Redeemer '' governments that displaced
the Republican governments . After 1877 , support for white supremacy generally caused whites to vote for Democrats and the region became known as the `` Solid
South . '' Until the end of the 19th century , black Republicans continued to elect numerous candidates to local office , although Democrats controlled most
state representative and statewide seats , except for a brief period of fusion governments supported by Republicans and Populists . The majority of white voters
supported national Democratic candidates well into the 20th century before shifting to the Republican Party . This later shift to the Republican party followed
the 1964 Civil Rights Act , which was introduced by Democratic President Lyndon B. Johnson and supported by most Republicans and northern Democrats .
</item 10>

<item 11>
Compromise of 1877
U of Michigan Press . p. 211 . Jump up ^ C. Vann Woodward ( 1991 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Oxford UP .
pp. 200 -- 2 ` . Jump up ^ Downs , 2012 Jump up ^ C. Vann Woodward ( 1991 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction .
Oxford UP . pp. 200 -- 2 ` . ^ Jump up to : Allan Peskin , `` Was There a Compromise of 1877 ? '' , The Journal of American History Vol. 60 , No. 1 ( Jun. ,
1973 ) , pp. 63 - 75 , via JSTOR Jump up ^ Vincent P. DeSantis , `` Rutherford B. Hayes and the Removal of the Troops and the End of Reconstruction , '' in J.
Morgan Kousser and James M. McPherson , eds.
</item 11>

<item 12>
Compromise of 1877
( Oxford University Press , 1982 ) pp. 417 -- 50 . Downs , Gregory P. ( 2012 ) . `` The Mexicanization of American Politics : The United States ' Transnational
Path from Civil War to Stabilization '' . The American Historical Review . 117 ( 2 ) : 387 -- 409 . doi : 10.1086 / ahr. 117.2. 387 . Frantz , Edward O . The
Door of Hope : Republican Presidents and the First Southern Strategy , 1877 -- 1933 ( University Press of Florida . 2011 ) Peskin , Allan ( 1973 ) . `` Was
There a Compromise of 1877 '' . The Journal of American History . 60 ( 1 ) : 63 -- 75 . doi : 10.2307 / 2936329 . ISSN 1936 - 0967 . JSTOR 2936329 -- via JSTOR
. ( Registration required ( help ) ) . Polakoff , Keith Ian .
</item 12>

<item 13>
Compromise of 1877
Compromise of 1877 - wikipedia Compromise of 1877 Jump to : navigation , search A political cartoon by Joseph Keppler depicts Roscoe Conkling as a character
Mephistopheles ( the Devil ) while Rutherford B. Hayes strolls off with the prize of the `` Solid South '' depicted as a woman . The caption quotes Goethe : ``
Unto that Power he doth belong Which only doeth Right while ever willing Wrong . '' The Compromise of 1877 was an informal , unwritten deal that settled the
intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally
ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the
understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina ,
Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take
effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida .
</item 13>

<item 14>
Compromise of 1877
Democratic groups worked to suppress black voting by intimidation and fraud but , after regaining power again at the turn of the 20th century , passed
constitutions and laws to disenfranchise blacks ( as well as many poor whites ) in states such as Alabama and others . As there was no change in congressional
apportionment , southern whites accrued great power by controlling all the seats of the region based on states ' total populations . In The Mexicanization of
American Politics : The United States ' Transnational Path from Civil War to Stabilization ( 2012 ) , Downs rejects the idea that this was an era of easy
reconciliation and political stability . Instead he shows many Americans feared `` Mexicanization '' of politics , whereby force would be used to settle a
presidential election , as force had been used to settle certain state elections in the South . Downs explores how Mexicanization was roundly rejected and
stability was achieved .
</item 14>

<item 15>
Compromise of 1877
, Region , Race , and Reconstruction : Essays in Honor of C. Van Woodward ( New York , 1982 ) , 417 - 50 Jump up ^ Michael Les Benedict , `` Southern Democrats
in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal of Southern History ( 1980 ) : 489 - 524 . Further reading ( edit )
Benedict , Michael Les . `` Southern Democrats in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal of Southern History ( 1980
) : 489 - 524 . in JSTOR Clendenen , Clarence C. ( October 1969 ) . `` President Hayes ' `` Withdrawal '' of the Troops : An Enduring Myth `` . The South
Carolina Historical Magazine . 70 ( 4 ) : 240 -- 250 . DeSantis , Vincent P. `` Rutherford B. Hayes and the Removal of the Troops and the End of Reconstruction
'' in Region , Race and Reconstruction edited by Morgan Kousser and James McPherson .
</item 15>

<item 16>
Compromise of 1877
Hayes Presidential Library Southernspaces.org : `` Corporations , Corruption , and the Modern Lobby : A Gilded Age Story of the West and the South in Washington
, D.C. '' -- by Richard White in Southern Spaces ( 16 April 2009 ) . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Compromise_of_1877&oldid=835984417 '' Categories : Reconstruction Era African - American history History of the
Southern United States 1877 in the United States Rutherford B. Hayes Hidden categories : All articles with unsourced statements Articles with unsourced
statements from November 2016 Articles with unsourced statements from August 2017 Pages with login required references or sources Talk Contents About Wikipedia
Español Français 한국어 Lietuvių 日本 語 Português Русский Simple English Svenska Edit links This page was last edited on 11 April 2018 , at 23 : 51 . Text is
available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and
Privacy Policy .
</item 16>

<item 17>
Connecticut Compromise
It was not until July 23 that representation was finally settled . What was ultimately included in the constitution was a modified form of this plan , partly
because the larger states disliked it . In committee , Benjamin Franklin modified Sherman 's proposal to make it more acceptable to the larger states . He added
the requirement that revenue bills originate in the house . The final vote on the Connecticut Compromise on July 16 left the Senate looking to the Confederation
Congress . In the preceding weeks of debate , James Madison of Virginia , Rufus King of New York , and Gouverneur Morris of Pennsylvania each vigorously opposed
the compromise for this reason . For the nationalists , the Convention 's vote for the compromise was a stunning defeat . However , on July 23 , they found a
way to salvage their vision of an elite , independent Senate . Just before most of the convention 's work was referred to the Committee of Detail , Gouverneur
Morris and Rufus King moved that state 's members in the Senate be given individual votes , rather than voting en bloc , as they had in the Confederation
Congress .
</item 17>

<item 18>
Connecticut Compromise
The small States became increasingly discontented , and some threatened to withdraw . On July 2 , the Convention was deadlocked over giving each State an equal
vote in the upper house , with five States in the affirmative , five in the negative , and one divided . The problem was referred to a committee consisting of
one delegate from each State to reach a compromise . On July 5 , the committee submitted its report , which became the basis for the `` Great Compromise '' of
the Convention . The report recommended that in the upper house each State should have an equal vote and in the lower house , each State should have one
representative for every 40,000 inhabitants , counting slaves as three - fifths of an inhabitant , and that money bills should originate in the lower house (
not subject to amendment by the upper chamber ) . After six weeks of turmoil , North Carolina switched its vote to equal representation per state and
Massachusetts abstained , and a compromise was reached , being called the `` Great Compromise . ''
</item 18>

<item 19>
Compromise of 1877
He tightened military security , and nobody marched on Washington . Hayes was peacefully inaugurated . Points 1 and 2 of the compromise took effect . Hayes had
already announced his support for the restoration of `` home rule , '' which would involve federal troop removal , before the election . It was not unusual ,
nor unexpected , for a president , especially one so narrowly elected , to select a cabinet member favored by the other party . Points 3 and 4 were never
enacted ; it is possible there was no firm agreement about them . Whether by informal deal or simply reassurances already in line with Hayes 's announced plans
, talks with Southern Democrats satisfied the worries of many . This prevented a Congressional filibuster that had threatened to extend resolution of the
election dispute beyond Inauguration Day 1877 . Interpretations ( edit ) C. Vann Woodward ( 1951 ) argued for an economic interpretation , saying that emerging
business and industry interests of the New South found common ground with Republican businessmen , particularly with the railroads .
</item 19>

<item 20>
Compromise of 1877
military forces from the former Confederate states . At the time , U.S. troops remained in only Louisiana , South Carolina , and Florida , but the Compromise
completed their withdrawal from the region . The appointment of at least one Southern Democrat to Hayes ' cabinet . ( David M. Key of Tennessee was appointed as
Postmaster General . ) The construction of another transcontinental railroad using the Texas and Pacific in the South ( this had been part of the `` Scott Plan
, '' proposed by Thomas A. Scott of the Pennsylvania Railroad ; he had initiated negotiations resulting in the final compromise ) . Legislation to help
industrialize the South and restore its economy following Reconstruction and the Civil War . The right to deal with blacks without northern interference . In
exchange , Democrats would accept the Republican Hayes as president by not employing the filibuster during the joint session of Congress needed to confirm the
election . Results ( edit ) After the Compromise , a few Democrats complained loudly that Tilden had been cheated . There was talk of forming armed units that
would march on Washington , but President Grant was ready for that . He tightened military security , and nobody marched on Washington . Hayes was peacefully
inaugurated .
</item 20>
=== END ITEM id=9274b23b5aa6d5dd ===
