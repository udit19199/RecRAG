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

=== ITEM id=c5e9aa6405aa2fb9 ===
Gold sentences and facts:
Sentence 0: Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the electronica band Republica.
  Fact 0.0: Samantha Marie Sprackling was born on 3 June 1968.
  Fact 0.1: Samantha Marie Sprackling was born in Lagos, Nigeria.
  Fact 0.2: Samantha Marie Sprackling is more commonly known as Saffron.
  Fact 0.3: Samantha Marie Sprackling is a singer.
  Fact 0.4: Samantha Marie Sprackling is a songwriter.
  Fact 0.5: Samantha Marie Sprackling is an actress.
  Fact 0.6: Samantha Marie Sprackling is the lead singer of the electronica band Republica.
Sentence 1: Myles Richard Kennedy (born Myles Richard Bass; November 27, 1969) is an American musician, singer, and songwriter, best known as the lead vocalist and rhythm guitarist of the rock band Alter Bridge, and as the lead vocalist in guitarist Slash's backing band, known as Myles Kennedy and the Conspirators.
  Fact 1.0: Myles Richard Kennedy was born Myles Richard Bass.
  Fact 1.1: Myles Richard Kennedy was born on November 27, 1969.
  Fact 1.2: Myles Richard Kennedy is an American musician.
  Fact 1.3: Myles Richard Kennedy is an American singer.
  Fact 1.4: Myles Richard Kennedy is an American songwriter.
  Fact 1.5: Myles Richard Kennedy is best known as the lead vocalist and rhythm guitarist of the rock band Alter Bridge.
  Fact 1.6: Myles Richard Kennedy is the lead vocalist in guitarist Slash's backing band.
  Fact 1.7: Slash's backing band is known as Myles Kennedy and the Conspirators.
Sentence 2:  A former guitar instructor from Spokane, Washington, he has worked as a session musician and songwriter, making both studio and live appearances with several artists, and has been involved with several projects throughout his career.
  Fact 2.0: Myles Richard Kennedy is a former guitar instructor.
  Fact 2.1: Myles Richard Kennedy is from Spokane, Washington.
  Fact 2.2: Myles Richard Kennedy has worked as a session musician.
  Fact 2.3: Myles Richard Kennedy has worked as a songwriter.
  Fact 2.4: Myles Richard Kennedy has made studio appearances with several artists.
  Fact 2.5: Myles Richard Kennedy has made live appearances with several artists.
  Fact 2.6: Myles Richard Kennedy has been involved with several projects throughout his career.

Retrieved items:
<item 1>
List of songs recorded by Myles Kennedy
Myles Kennedy is an American rock musician.

 Born in Boston, Massachusetts, he originally began his musical career in Spokane, Washington as the guitarist in jazz band Cosmic Dust.

 After recording 1991's "Journey", he left to form alternative rock band Citizen Swing in 1992.

 The group released two albums, 1992's "Cure Me with the Groove" and 1996's "Deep Down", on both of which Kennedy was co-credited for songwriting.

 Kennedy's next band was The Mayfield Four, which he co-founded with guitarist Craig Johnson, bassist Marty Meisner and drummer Zia Uddin in 1996.

 The frontman wrote most of the material on the band's 1998 debut "Fallout" and all of the songs on 2001's "Second Skin".
</item 1>

<item 2>
Myles Kennedy
Myles Richard Kennedy (born Myles Richard Bass; November 27, 1969) is an American musician, singer, and songwriter, best known as the lead vocalist and rhythm
guitarist of the rock band Alter Bridge, and as the lead vocalist in guitarist Slash's backing band, known as Myles Kennedy and the Conspirators.

 A former guitar instructor from Spokane, Washington, he has worked as a session musician and songwriter, making both studio and live appearances with several
artists, and has been involved with several projects throughout his career.
</item 2>

<item 3>
Cosmic Dust (band)
Cosmic Dust, also known as the Cosmic Dust Fusion Band, is an instrumental jazz band formed in 1990 by Jim Templeton.

 The band was the first well-known group that guitarist Myles Kennedy played in.

 The original lineup consisted of Jim Templeton on keyboard, Gary Edighoffer on saxophone, Clipper Anderson on double bass, Myles Kennedy on guitar, and Scott
Reusser on drums.

 Kennedy eventually left the band and went on to become the lead vocalist/lead guitarist for a jazz fusion group called Citizen Swing and later an alternative
rock band called The Mayfield Four.

 Kennedy is now fronting and playing guitar for the hard rock/alternative metal band Alter Bridge, which he helped form with Creed members Mark Tremonti, Scott
Phillips, and Brian Marshall in 2004, and is also the lead vocalist for Slash's solo band on tour.
</item 3>

<item 4>
Rock Star Supernova
Rock Star Supernova was a reality television-formed supergroup consisting of drummer Tommy Lee (Mötley Crüe), bassist Jason Newsted (ex-Metallica), guitarist
Gilby Clarke (ex-Guns N' Roses) and singer Lukas Rossi.

 The band was formed during the second season of the Rock Star Reality TV series which was called .
</item 4>

<item 5>
Daron Malakian
Daron Vartan Malakian (Armenian: Տարօն/Տարոն Վարդան Մալաքեան, born July 18, 1975) is an Armenian–American singer-songwriter, multi-instrumentalist, and record
producer.

 He is best known as the guitarist, songwriter and second vocalist of the rock band System of a Down and as the lead vocalist, lead guitarist and songwriter of
the band Scars on Broadway.

 Like the rest of the Hollywood-based band System of a Down, he is of Armenian ancestry, but he is the only member to have been born in the United States.

 Daron Malakian is known for his distinctive playing and is ranked 40th in Loudwire's list of "Top 50 Hard Rock + Metal Guitarists Of All Time" and #11 in
MusicRadar's poll, "The 20 Greatest Metal Guitarists Ever".

 He is placed 30th in Guitar World's List of The 100 Greatest Heavy Metal Guitarists of All Time.
</item 5>

<item 6>
M. G. Kelly
Gary Sinclair (born 1952 in Ada, Oklahoma), known professionally as Michael Gary “M.G.” Kelly and Machine Gun Kelly, is an American actor, disc jockey and radio
personality.

 In addition to hosting several radio programs over the years, Kelly has held several acting roles as a disc jockey; also, he has served as an offstage
announcer on two game shows.
</item 6>

<item 7>
Myles Kennedy discography
The full discography of rock musician Myles Kennedy consists of eleven studio albums, two concert films, four live albums, two extended plays, and thirteen
singles in total, in addition to eleven studio tracks that he has appeared on as a featured artist, one of which was a single.

 Born in Boston on November 27, 1969, Kennedy is currently a member of the rock band Alter Bridge, with whom he has released four studio albums, two concert
films, and several singles.

 He is also the frontman of Slash's touring group, and with Slash he has released a live album, "Live in Manchester", the first of a series of live albums
released throughout the summer of 2010, and "", another live album released in 2011.

 In 2012, he released a collaboration studio album with Slash titled "Apocalyptic Love", which is billed to Slash featuring Myles Kennedy and the Conspirators,
as well as the 2014 followup titled "World on Fire".

 With The Mayfield Four, he released two studio albums, two extended plays, and four singles; with Citizen Swing, two studio albums; and with Cosmic Dust, one
studio album.
</item 7>

<item 8>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 8>

<item 9>
Orpheo McCord
Orpheo McCord (born 1979) is an American drummer and percussionist.

 He is an original member of Edward Sharpe and the Magnetic Zeros, and a former member of The Fall, Fool's Gold and Cass McCombs.
</item 9>

<item 10>
World on Fire (Slash song)
"World on Fire" is a song by American hard rock guitarist Slash, featuring vocalist Myles Kennedy and backing band The Conspirators.

 Written by Slash and Kennedy, it is the title track of the guitarist's third solo album (the second with Kennedy and The Conspirators) "World on Fire".

 Released as the album's lead single, "World on Fire" topped the US "Billboard" Mainstream Rock Songs chart.
</item 10>

<item 11>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 11>

<item 12>
World on Fire World Tour
The World on Fire World Tour is the third concert tour by lead guitarist Slash as a solo artist, which started in July 2014 and was scheduled to resume in late
2015, in support of Slash's third solo album "World on Fire".

 The tour features the same backing band that performed with Slash during his two last tours, billed as "Slash featuring Myles Kennedy and The Conspirators",
featuring Myles Kennedy handling lead vocal, bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 12>

<item 13>
Profiles span musicians across jazz, rock, metal, electronic, gospel, and pop. Robert Glasper has three Grammys; Carlos Santana, ten Grammys and a landmark
Latin-rock fusion career. Daron Malakian (System of a Down), Gaahl (Gorgoroth), Roy Khan (Kamelot), Toshi (X Japan), and Rivermaya’s former guitarist Perfecto
de Castro are noted rock figures. Relient K’s Matt Thiessen, electronic artists Greg Davis and
</item 13>

<item 14>
Apocalyptic Love World Tour
The Apocalyptic Love World Tour is the second concert tour by ex-Guns N' Roses lead guitarist Slash as a solo artist.

 The tour features the same backing band that toured with Slash during his first solo tour, though this time the act is billed as "Slash featuring Myles Kennedy
and The Conspirators".

 The tour is in support of Slash's second solo album "Apocalyptic Love", which features Myles Kennedy handling lead vocal duties on all songs, as well as his
touring band members: bassist Todd Kerns, drummer Brent Fitz and rhythm guitarist Frank Sidoris.
</item 14>

<item 15>
The material surveys rock albums, bands, tours, and Myles Kennedy’s career. Highlights include Juke Kartel’s 2010 album *Levolution*; OneRepublic’s
five-continent Native Tour; Van Halen, Journey, Kiss, U2, Bon Jovi, and other major tours; and 2010’s Blackdiamondskye. It traces Kennedy from jazz band Cosmic
Dust through Citizen Swing and The Mayfield Four to Alter Bridge and Slash’s Conspirators, including his
</item 15>

<item 16>
Let Rock Rule Tour
The Let Rock Rule Tour was a concert tour by American hard rock band Aerosmith that featured Slash (with Myles Kennedy and the Conspirators) as the opening act.

 The tour sent both acts to various locations across North America from July to September 2014 and included two festival concerts and eighteen regular concerts.

 In addition, Aerosmith performed a private show in the middle of the tour.

 Slash with Myles Kennedy & the Conspirators did not perform at Rock Fest in Wisconsin or at the private show, but performed at all of the other concerts.
</item 16>

<item 17>
Saffron (singer)
Samantha Marie Sprackling (born 3 June 1968, Lagos, Nigeria) more commonly known as Saffron, is a singer, songwriter, actress and the lead singer of the
electronica band Republica.

 She also performed in London's "Starlight Express" for two years, appeared in the music video for the Chesney Hawkes hit, "The One and Only", and as a dancer
in the music video for N-Joi's single, "Mindflux".
</item 17>

<item 18>
Mike Byrne (musician)
Michael William Byrne (born February 6, 1990) is a drummer who was a member of the band The Smashing Pumpkins.

 When Pumpkins frontman Billy Corgan called for rehearsals to replace Jimmy Chamberlin, Byrne auditioned and was chosen out of thousands of applicants.

 He played drums in Sky Saxon tribute band Spirits in the Sky for 6 shows in August 2009, along with Corgan, Kerry Brown, Kevin Dippold, Mark Tulin, Linda
Strawberry, Ysanne Spevack, Mark Weitz, and Dave Navarro, and also performs drums on the ongoing Pumpkins 44-song project, "Teargarden by Kaleidyscope".

 As a part of "Teargarden", Mike contributed drumming duties on "Oceania", the Pumpkins' eighth full-length album.

 On April 17, 2010, Byrne played his first show under the Smashing Pumpkins moniker in celebration of Record Store Day.
</item 18>

<item 19>
Bent to Fly
"Bent to Fly" is a song by American hard rock guitarist Slash, featuring vocalist Myles Kennedy and backing band The Conspirators.

 Written by Slash and Kennedy, it was released as the second single from the guitarist's third solo album (the second with Kennedy and The Conspirators), "World
on Fire".

 The song was used as the theme song for the 2014 National Rugby League Finals series, and Slash performed the song live at ANZ Stadium as pre-show
entertainment for the league's grand final that year.
</item 19>

<item 20>
Ted Kooshian
Ted Kooshian (born October 8, 1961) is an American jazz pianist, keyboardist, and composer, who has performed with Aretha Franklin, Chuck Berry, Marvin
Hamlisch, Sarah Brightman, Il Divo, and Blood, Sweat, and Tears.

 Kooshian has played in many Broadway pit orchestras, and has been a member of the Ed Palermo Big Band since 1994.

 Originally from San Jose, California, Kooshian has been performing since the 1980s.
</item 20>
=== END ITEM id=c5e9aa6405aa2fb9 ===

=== ITEM id=cda62b8fbb5b7510 ===
Gold sentences and facts:
Sentence 0: We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him . Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs .
  Fact 0.0: We admitted we were powerless over alcohol.
  Fact 0.1: We admitted our lives had become unmanageable.
  Fact 0.2: We came to believe that a Power greater than ourselves could restore us to sanity.
  Fact 0.3: We made a decision to turn our will and our lives over to the care of God as we understood Him.
  Fact 0.4: We made a searching and fearless moral inventory of ourselves.
  Fact 0.5: We admitted to God, to ourselves, and to another human being the exact nature of our wrongs.
  Fact 0.6: We were entirely ready to have God remove all these defects of character.
  Fact 0.7: We humbly asked God to remove our shortcomings.
  Fact 0.8: We made a list of all persons we had harmed.
  Fact 0.9: We became willing to make amends to all persons we had harmed.
  Fact 0.10: We made direct amends to such people wherever possible, except when to do so would injure them or others.
  Fact 0.11: We continued to take personal inventory.
  Fact 0.12: When we were wrong, we promptly admitted it.
  Fact 0.13: We sought through prayer and meditation to improve our conscious contact with God as we understood Him.
  Fact 0.14: We prayed only for knowledge of God's will for us.
  Fact 0.15: We prayed only for the power to carry out God's will for us.
  Fact 0.16: Having had a spiritual awakening as the result of these steps, we tried to carry this message to alcoholics.
  Fact 0.17: We tried to practice these principles in all our affairs.
Sentence 1: We admitted we were powerless over alcohol -- that our lives had become unmanageable .
  Fact 1.0: We admitted we were powerless over alcohol.
  Fact 1.1: We admitted our lives had become unmanageable.

Retrieved items:
<item 1>
Twelve-step program
As AA chapters were increasing in number during the 1930s and 1940s , the guiding principles were gradually defined as the Twelve Traditions . A singleness of
purpose emerged as Tradition Five : `` Each group has but one primary purpose -- to carry its message to the alcoholic who still suffers '' . Consequently ,
drug addicts who do not suffer from the specifics of alcoholism involved in AA hoping for recovery technically are not welcome in `` closed '' meetings unless
they have a desire to stop drinking alcohol . The principles of AA have been used to form many numbers of other fellowships specifically designed for those
recovering from various pathologies ; each emphasizes recovery from the specific malady which brought the sufferer into the fellowship . Twelve steps ( edit )
For more details on this topic , see List of Twelve Step alternate wordings . The following are the original twelve steps as published by Alcoholics Anonymous :
We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to
sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him .
</item 1>

<item 2>
Twelve-step program
Twelve Traditions ( edit ) Main article : Twelve Traditions The Twelve Traditions accompany the Twelve Steps . The Traditions provide guidelines for group
governance . They were developed in AA in order to help resolve conflicts in the areas of publicity , politics , religion and finances . Alcoholics Anonymous '
Twelve Traditions are : Our common welfare should come first ; personal recovery depends upon AA unity . For our group purpose there is but one ultimate
authority -- a loving God as He may express Himself in our group conscience . Our leaders are but trusted servants ; they do not govern . The only requirement
for AA membership is a desire to stop drinking . Each group should be autonomous except in matters affecting other groups or AA as a whole . Each group has but
one primary purpose -- to carry its message to the alcoholic who still suffers . An AA group ought never endorse , finance , or lend the AA name to any related
facility or outside enterprise , lest problems of money , property , and prestige divert us from our primary purpose . Every AA group ought to be fully self -
supporting , declining outside contributions . Alcoholics Anonymous should remain forever non-professional , but our service centers may employ special workers
.
</item 2>

<item 3>
Twelve-step program
. Alcoholics Anonymous World Services . ISBN 1 - 893007 - 16 - 2 . OCLC 32014950 . Jump up ^ `` World Service Board of Trustees Bulletin # 13 : Some thoughts
regarding our relationship to Alcoholics Anonymous '' . Narcotics Anonymous World Services . February 23 , 2007 . Archived from the original on October 6 , 2007
. Retrieved October 7 , 2007 . Jump up ^ `` NA History Chronology '' . January 13 , 2006 . Archived from the original on March 3 , 2009 . Retrieved October 7 ,
2007 . 1953 : ... this committee met regularly ... From the beginning ... 12 Steps ... 12 Traditions ... All Steps had ' We ' Jump up ^ `` The 12 Steps of
Recovery '' . Archived from the original on 2012 - 11 - 05 . Retrieved August 28 , 2010 . Jump up ^ `` The Twelve Steps of Marijuana Anonymous '' . Retrieved
September 28 , 2012 . Jump up ^ Bill W.
</item 3>

<item 4>
Twelve-step program
Contents ( hide ) 1 Overview 2 History 3 Twelve Steps 4 Twelve Traditions 5 Process 6 Sponsorship 7 Effectiveness 8 Criticism 8.1 Confidentiality 8.2 Cultural
identity 9 See also 10 References 11 Further reading 11.1 Scholarly publications Overview ( edit ) Twelve - step methods have been adapted to address a wide
range of alcoholism , substance - abuse and dependency problems . Over 200 self - help organizations -- often known as fellowships -- with a worldwide
membership of millions -- now employ twelve - step principles for recovery . Narcotics Anonymous was formed by addicts who did not relate to the specifics of
alcohol dependency . Demographic preferences related to the addicts ' drug of choice has led to the creation of Cocaine Anonymous , Crystal Meth Anonymous and
Marijuana Anonymous . Behavioral issues such as compulsion for , and / or addiction to , gambling , crime , food , sex , hoarding , debting and work are
addressed in fellowships such as Gamblers Anonymous , Overeaters Anonymous , Sexaholics Anonymous and Debtors Anonymous .
</item 4>

<item 5>
Twelve-step program
The majority of twelve - step programs , however , address illnesses other than substance addiction . For example , the third - largest twelve - step program ,
Al - Anon , assists family members and friends of people who have alcoholism and other addictions . About twenty percent of twelve - step programs are for
substance addiction recovery , the other eighty percent address a variety of problems from debt to depression . It would be an error to assume the effectiveness
of twelve - step methods at treating problems in one domain translates to all or to another domain , therefore readers are directed to relevant sections in each
group 's article . Criticism ( edit ) See also : Alcoholics Anonymous : Criticism , Gamblers Anonymous § Criticism , Narcotics Anonymous § Controversies ,
Gamblers Anonymous : Criticism , Narcotics Anonymous : Controversies , and Overeaters Anonymous : Criticism The criticisms of twelve - step groups are as varied
as the pathologies they address . People have attended twelve - step meetings , only to find success eluded them . Their varied success rate and the belief in a
Higher Power suggested in them , are common criticisms of their universal applicability and efficacy .
</item 5>

<item 6>
Twelve-step program
It is in this spirit that members often identify themselves along with an admission of their problem , often as `` Hi , I 'm ( first name only ) , and I 'm an
alcoholic '' . Sponsorship ( edit ) A sponsor is a more experienced person in recovery who guides the less - experienced aspirant ( `` sponsee '' ) through the
program 's twelve steps . New members in twelve - step programs are encouraged to secure a relationship with at least one sponsor who both has a sponsor and has
taken the twelves steps themselves . Publications from twelve - step fellowships emphasize that sponsorship is a `` one on one '' nonhierarchical relationship
of shared experiences focused on working the Twelve Steps . According to Narcotics Anonymous : Sponsors share their experience , strength , and hope with their
sponsees ... A sponsor 's role is not that of a legal adviser , a banker , a parent , a marriage counselor , or a social worker . Nor is a sponsor a therapist
offering some sort of professional advice . A sponsor is simply another addict in recovery who is willing to share his or her journey through the Twelve Steps .
Sponsors and sponsees participate in activities that lead to spiritual growth .
</item 6>

<item 7>
Twelve-step program
PMID 10883547 . Harris , J. , Best , D. , Gossop , M. , Marshall , J. , Man , L. - H. , Manning , V. ; et al. ( March 2003 ) . `` Prior alcoholics anonymous (
AA ) affiliation and the acceptability of the twelve steps to patients entering UK statutory addiction treatment '' . Journal of Studies on Alcohol . 64 ( 2 ) :
257 -- 261 . PMID 12713200 . CS1 maint : Multiple names : authors list ( link ) Humphreys , K. ( May 2006 ) . `` The trials of Alcoholics Anonymous '' .
Addiction. 101 ( 5 ) : 617 -- 618 . doi : 10.1111 / j. 1360 - 0443.2006. 01447. x . PMID 16669879 . Kurtz , L.F. , & Fisher , M. ( May 2003 ) . `` Twelve - step
recovery and community service '' . Health & Social Work .
</item 7>

<item 8>
Twelve-step program
Retrieved December 19 , 2015 . Jump up ^ Crape , Byron L. ; Latkin , Carl A. ; Laris , Alexandra S. ; Knowlton , Amy R. ( February 2002 ) . `` The effects of
sponsorship in 12 - step treatment of injection drug users '' . Drug and Alcohol Dependence. 65 ( 3 ) : 291 -- 301 . doi : 10.1016 / S0376 - 8716 ( 01 ) 00175 -
2 . PMID 11841900 . Jump up ^ `` NCJRS Abstract : National Criminal Justice Reference Service '' . Ncjrs.gov . February 1 , 2002 . Retrieved March 5 , 2009 .
Jump up ^ Makela , Klaus ( 1996 ) . Alcoholics Anonymous as a Mutual - help Movement : A Study in Eight Societies . University of Wisconsin Press . ISBN 0 - 299
- 15004 - 6 . Jump up ^ Saulnier , Christine Flynn ( 1996 ) .
</item 8>

<item 9>
Twelve-step program
Jump up ^ Saulnier , Christine Flynn ( 1996 ) . `` Images of the Twelve - Step Model , and Sex and Love Addiction in an Alcohol Intervention Group for Black
Women '' . Journal of Drug Issues . 26 ( 1 ) : 95 -- 123 . doi : 10.1177 / 002204269602600107 . Jump up ^ Brandsma , Jeffrey M. ; Dicarli , M ( 1976 ) . ``
Toward a More Rational Alcoholics Anonymous '' . Rational Living . 11 ( 1 ) : 35 -- 37 . doi : 10.1016 / j. nuclcard. 2007.06. 118 . ISSN 0034 - 0049 . OCLC
1763461 . PMID 17826317 . ^ Jump up to : Levine , Betsy ; Kellen , Bonnie ( 2000 ) . `` Chapter 18 : Debtors Anonymous and Psychotherapy '' . In Benson , April
Lane . I shop , therefore I am : compulsive buying and search for shelf . pp. 431 -- 454 .
</item 9>

<item 10>
Twelve-step program
Twelve - step program - wikipedia Twelve - step program Jump to : navigation , search A twelve - step program is a set of guiding principles outlining a course
of action for recovery from addiction , compulsion , or other behavioral problems . Originally proposed by Alcoholics Anonymous ( AA ) as a method of recovery
from alcoholism , the Twelve Steps were first published in the 1939 book Alcoholics Anonymous : The Story of How More Than One Hundred Men Have Recovered from
Alcoholism . The method was adapted and became the foundation of other twelve - step programs . As summarized by the American Psychological Association , the
process involves the following : admitting that one can not control one 's alcoholism , addiction or compulsion ; recognizing a higher power that can give
strength ; examining past errors with the help of a sponsor ( experienced member ) ; making amends for these errors ; learning to live a new life with a new
code of behavior ; helping others who suffer from the same alcoholism , addictions or compulsions .
</item 10>

<item 11>
Twelve-step program
ISSN 1552 - 6879 . OCLC 1783135 . Jump up ^ Alcoholics Anonymous ( 2001 - 06 - 01 ) . `` Chapter 2 : There Is a Solution '' . Alcoholics Anonymous ( PDF ) ( 4th
ed . ) . Alcoholics Anonymous World Services . p. 21 . ISBN 1893007162 . OCLC 32014950 . At some stage of his drinking career , he begins to lose all control of
his liquor consumption , once he starts to drink . Jump up ^ Alcoholics Anonymous ( 2001 - 06 - 01 ) . `` Chapter 2 : There Is a Solution '' . Alcoholics
Anonymous ( PDF ) ( 4th ed . ) . Alcoholics Anonymous World Services . p. 21 . ISBN 1893007162 . OCLC 32014950 . These observations would be academic and
pointless if ( he ) never took the first drink , thereby setting the terrible cycle in motion .
</item 11>

<item 12>
Twelve-step program
Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were
entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and
became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued
to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as
we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these
steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs . In some cases , where other twelve - step groups
have adapted the AA steps as guiding principles , step one is uniquely different for each organization , these are sometimes altered to emphasize principles
important to those particular fellowships , or to remove gender - biased language .
</item 12>

<item 13>
Twelve-step program
Confidentiality ( edit ) The Twelve Traditions encourage members to practice the spiritual principle of anonymity in the public media and members are also asked
to respect each others ' confidentiality . This is a group norm , however , and not legally mandated ; there are no legal consequences to discourage those
attending twelve - step groups from revealing information disclosed during meetings . Statutes on group therapy do not encompass those associations that lack a
professional therapist or clergyman to whom confidentiality and privilege might apply . Professionals and paraprofessionals who refer patients to these groups ,
to avoid both civil liability and licensure problems , have been advised that they should alert their patients that , at any time , their statements made in
meetings may be disclosed . Cultural identity ( edit ) One review warned of detrimental iatrogenic effects of twelve - step philosophy and labeled the
organizations as cults , while another review asserts that these programs bore little semblance to religious cults and that the techniques used appeared
beneficial to some . Another study found that a twelve - step program 's focus on self - admission of having a problem increases deviant stigma and strips
members of their previous cultural identity , replacing it with the deviant identity .
</item 13>

<item 14>
Twelve-step program
`` Twelve - step recovery and community service '' . Health & Social Work . 28 ( 2 ) : 137 -- 145 . doi : 10.1093 / hsw / 28.2. 137 . CS1 maint : Multiple names
: authors list ( link ) Lile , B. ( 2003 ) . `` Twelve step programs : An update '' . Addictive Disorders & Their Treatment . 2 ( 1 ) : 19 -- 24 . Morgenstern ,
J. , Bux , D. , Labouvie , E. , Blanchard , K.A. , & Morgan , T.J. ( November 2002 ) . `` Examining mechanisms of action in 12 - step treatment : The role of 12
- step cognitions '' . Journal of Studies on Alcohol . 63 ( 6 ) : 665 -- 672 . PMID 12529066 . CS1 maint : Multiple names : authors list ( link ) Sheehan , T. (
2004 ) . `` Twelve Step Facilitation : A Necessary Treatment for Offenders '' .
</item 14>

<item 15>
Twelve-step program
137.4. 409 . PMID 6987904 . Jump up ^ Alcoholics Anonymous ( 1976 - 06 - 01 ) . `` Appendix II . Spiritual Experience '' . Alcoholics Anonymous . Alcoholics
Anonymous World Services . ISBN 0916856593 . OCLC 32014950 . Archived from the original on 2009 - 04 - 27 . Jump up ^ Hayes , Terrell ( February 2000 ) . ``
Stigmatizing Indebtedness : Implications for Labeling Theory '' . Symbolic Interaction. 23 ( 1 ) : 29 -- 46 . doi : 10.1525 / si. 2000.23. 1.29 . ^ Jump up to :
`` Sponsorship Q&A ( pamphlet ) '' ( PDF ) . New York : Alcoholics Anonymous World Services . Jump up ^ `` NYCMA : What is a Sponsor ? '' . New York Crystal
Meth Anonymous Intergroup . Archived from the original on 2016 - 04 - 04 . Retrieved October 8 , 2007 .
</item 15>

<item 16>
Twelve-step program
Retrieved September 28 , 2012 . Jump up ^ Bill W. ( April 1946 ) . `` Our A.A. Experience Has Taught Us That : '' . The A.A. Grapevine . Alcoholics Anonymous .
2 ( 11 ) . ISSN 0362 - 2584 . OCLC 50379271 . ^ Jump up to : Kurtz LF , Chambon A ( 1987 ) . `` Comparison of self - help groups for mental health '' . Health &
Social Work . 12 ( 4 ) : 275 -- 83 . PMID 3679015 . ^ Jump up to : Ronel , Natti ( 2000 ) . `` From Self - Help to Professional Care : An Enhanced Application
of the 12 - Step Program '' . The Journal of Applied Behavioral Science . 36 ( 1 ) : 108 -- 122 . doi : 10.1177 / 0021886300361006 . ISSN 1552 - 6879 . OCLC
1783135 .
</item 16>

<item 17>
Twelve-step program
. Van Nuys , CA : Narcotics Anonymous World Service Office . ISBN 0 - 912075 - 02 - 3 . OCLC 14377415 . Jump up ^ Crnkovic , A. Elaine ; DelCampo , Robert L. (
March 1998 ) . `` A Systems Approach to the Treatment of Chemical Addiction '' . Contemporary Family Therapy . Springer Science + Business Media . 20 ( 1 ) : 25
-- 36 . doi : 10.1023 / A : 1025084516633 . ISSN 1573 - 3335 . Jump up ^ Hartigan , Francis ( 2001 ) . Bill W. : A Biography of Alcoholics Anonymous Cofounder
Bill Wilson . pp. 161 -- 162 . ISBN 0 - 312 - 28391 - 1 . OCLC 42772358 . Jump up ^ http://www.barefootsworld.net/aatraditions-gv1946.html ^ Jump up to : `` The
Twelve Traditions '' . The A.A. Grapevine . Alcoholics Anonymous .
</item 17>

<item 18>
Twelve-step program
The A.A. Grapevine . Alcoholics Anonymous . 6 ( 6 ) . November 1949 . ISSN 0362 - 2584 . OCLC 50379271 . Jump up ^ Twelve Steps and Twelve Traditions . Hazelden
. February 2002 . ISBN 0 - 916856 - 01 - 1 . OCLC 13572433 . Jump up ^ `` For Anyone New Coming to A.A. ; For Anyone Referring People to A.A '' . Alcoholics
Anonymous World Services , Inc . Archived from the original on 2008 - 01 - 17 . Retrieved June 15 , 2006 . Jump up ^ Vaillant , George E. ( 2002 ) . ``
Singleness of Purpose '' ( PDF ) . About AA : A Newsletter for Professionals ( Fall / Winter ) . Jump up ^ Bill W. ( June 2001 ) . `` Chapter 5 : How It Works
'' . Alcoholics Anonymous ( PDF ) ( 4th ed . ) . Alcoholics Anonymous World Services .
</item 18>

<item 19>
Twelve-step program
The mental obsession is described as the cognitive processes that causes the individual to repeat the compulsive behavior after some period of abstinence ,
either knowing that the result will be an inability to stop or operating under the delusion that the result will be different . The description in the First
Step of the life of the alcoholic or addict as `` unmanageable '' refers to the lack of choice that the mind of the addict or alcoholic affords concerning
whether to drink or use again . The illness of the spiritual dimension , or `` spiritual malady , '' is considered in all twelve - step groups to be self -
centeredness . The process of working the steps is intended to replace self - centeredness with a growing moral consciousness and a willingness for self -
sacrifice and unselfish constructive action . In twelve - step groups , this is known as a spiritual awakening or religious experience . This should not be
confused with abreaction , which produces dramatic , but ephemeral , changes . In twelve - step fellowships , `` spiritual awakening '' is believed to develop ,
most frequently , slowly over a period of time . In accordance with the First Step , twelve - step groups emphasize self - admission by members of the problem
they are recovering from .
</item 19>

<item 20>
Twelve-step program
pp. 431 -- 454 . ISBN 0765702428 . OCLC 301650820 . CS1 maint : Multiple names : authors list ( link ) CS1 maint : Uses editors parameter ( link ) ^ Jump up to
: Coleman P ( 2005 - 12 - 01 ) . `` Privilege and confidentiality in 12 - step self - help programs . Believing the promises could be hazardous to an addict 's
freedom '' . The Journal of Legal Medicine . 26 ( 4 ) : 435 -- 74 . doi : 10.1080 / 01947640500364713 . PMID 16303734 . Jump up ^ Alexander , F. ; Rollins , M.
( 1985 ) . `` Alcoholics Anonymous : the unseen cult '' . California Sociologist . Los Angeles : California State University . 17 ( 1 ) : 33 -- 48 . ISSN 0162 -
8712 . OCLC 4025459 . Jump up ^ Wright , Kevin B. ( 1997 ) .
</item 20>
=== END ITEM id=cda62b8fbb5b7510 ===

=== ITEM id=e36092fb98507258 ===
Gold sentences and facts:
Sentence 0: The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of the Mahanadi Delta .
  Fact 0.0: The Eastern Coastal Plains refers to a wide stretch of landmass of India.
  Fact 0.1: The Eastern Coastal Plains lie between the Eastern Ghats and the Bay of Bengal.
  Fact 0.2: The Eastern Coastal Plains are wider and more level than the western coastal plains.
  Fact 0.3: The Eastern Coastal Plains stretch from Tamil Nadu in the south to West Bengal in the north.
  Fact 0.4: The Eastern Coastal Plains run through Andhra Pradesh and Odisha.
  Fact 0.5: Chilka Lake is a brackish water lake.
  Fact 0.6: Chilka Lake lies along the eastern coastal plain.
  Fact 0.7: Chilka Lake lies in the state of Odisha.
  Fact 0.8: Chilka Lake stretches to the south of the Mahanadi Delta.

Retrieved items:
<item 1>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 1>

<item 2>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 2>

<item 3>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 3>

<item 4>
Economy of India
-- World Bank : India Country Overview 2013 A critical problem facing India 's economy is the sharp and growing regional variations among India 's different
states and territories in terms of poverty , availability of infrastructure and socio - economic development . Six low - income states -- Assam , Chhattisgarh ,
Nagaland , Madhya Pradesh , Odisha and Uttar Pradesh -- are home to more than one - third of India 's population . Severe disparities exist among states in
terms of income , literacy rates , life expectancy and living conditions . The five - year plans , especially in the pre-liberalisation era , attempted to
reduce regional disparities by encouraging industrial development in the interior regions and distributing industries across states . The results have been
discouraging as these measures increased inefficiency and hampered effective industrial growth . The more advanced states have been better placed to benefit
from liberalisation , with well - developed infrastructure and an educated and skilled workforce , which attract the manufacturing and service sectors .
Governments of less - advanced states have tried to reduce disparities by offering tax holidays and cheap land , and focused on sectors like tourism which can
develop faster than other sectors .
</item 4>

<item 5>
Economy of India
It is upgrading its infrastructure . As of May 2014 , India had completed over 22,600 kilometres ( 14,000 mi ) of 4 - or 6 - lane highways , connecting most of
its major manufacturing , commercial and cultural centres . India 's road infrastructure carries 60 % of freight and 87 % of passenger traffic . Indian Railways
is the fourth - largest rail network in the world , with a track length of 114,500 kilometres ( 71,100 mi ) and 7,172 stations . This government - owned - and -
operated railway network carried an average of 23 million passengers a day , and over a billion tonnes of freight in 2013 . India has a coastline of 7,500
kilometres ( 4,700 mi ) with 13 major ports and 60 operational non-major ports , which together handle 95 % of the country 's external trade by volume and 70 %
by value ( most of the remainder handled by air ) . Nhava Sheva , Mumbai is the largest public port , while Mundra is the largest private sea port .
</item 5>

<item 6>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 6>

<item 7>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 7>

<item 8>
Agriculture in India
Of these , the groundwater system is the largest . Of the 160 million hectares of cultivated land in India , about 39 million hectare can be irrigated by
groundwater wells and an additional 22 million hectares by irrigation canals . In 2010 , only about 35 % of agricultural land in India was reliably irrigated .
About 2 / 3rd cultivated land in India is dependent on monsoons . The improvements in irrigation infrastructure in the last 50 years have helped India improve
food security , reduce dependence on monsoons , improve agricultural productivity and create rural job opportunities . Dams used for irrigation projects have
helped provide drinking water to a growing rural population , control flood and prevent drought - related damage to agriculture . Output ( edit ) Indian
agriculture is diverse , ranging from impoverished farm villages to developed farms using modern agricultural technologies . This image shows a farming
community in a more prosperous part of India . The changing face of Indian agriculture : formation of larger farms and adoption of wind power generation
technologies . A panoramic view of a rice , cassava and banana farm in Kerala state . A mustard farm in Rajasthan state . Amul : an integrated dairy with milk
processing plant in Gujarat state .
</item 8>

<item 9>
Agriculture in India
For example , one study reports 12 sites in the southern Indian states of Andhra Pradesh and Karnataka providing clear evidence of agriculture of pulses ( Vigna
radiata and Macrotyloma uniflorum ) , millet - grasses ( Brachiaria ramosa and Setaria verticillata ) , wheats ( Triticum dicoccum , Triticum durum / aestivum )
, barley ( Hordeum vulgare ) , hyacinth bean ( Lablab purpureus ) , pearl millet ( Pennisetum glaucum ) , finger millet ( Eleusine coracana ) , cotton (
Gossypium sp . ) , linseed ( Linum sp . ) , as well as gathered fruits of Ziziphus and two Cucurbitaceae . Some claim Indian agriculture began by 9000 BC as a
result of early cultivation of plants , and domestication of crops and animals . Settled life soon followed with implements and techniques being developed for
agriculture . Double monsoons led to two harvests being reaped in one year . Indian products soon reached trading networks and foreign crops were introduced .
</item 9>

<item 10>
India’s Eastern Coastal Plains stretch from Tamil Nadu to West Bengal, with major river deltas and Chilika Lagoon. Agriculture remains vital despite its
declining GDP share: it employs roughly half the workforce, supports major exports, and ranks among the world’s largest producers of crops, milk, and fish. The
Green Revolution achieved food self-sufficiency, while horticulture and fisheries expanded. However, yields remain below potential, and small farms, monsoon
dependence, weak irrigation, infrastructure, storage,
</item 10>

<item 11>
Agriculture in India
Bhumivargaha , an Indian Sanskrit text , suggested to be 2500 years old , classifies agricultural land into 12 categories : urvara ( fertile ) , ushara ( barren
) , maru ( desert ) , aprahata ( fallow ) , shadvala ( grassy ) , pankikala ( muddy ) , jalaprayah ( watery ) , kachchaha ( contiguous to water ) , sharkara (
full of pebbles and pieces of limestone ) , sharkaravati ( sandy ) , nadimatruka ( watered from a river ) , and devamatruka ( rainfed ) . Some archaeologists
believe that rice was a domesticated crop along the banks of the river Ganges in the sixth millennium BC . So were species of winter cereals ( barley , oats ,
and wheat ) and legumes ( lentil and chickpea ) grown in northwest India before the sixth millennium BC .
</item 11>

<item 12>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 12>

<item 13>
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 13>

<item 14>
India receives 1,208 mm of annual rainfall and has 1,123 billion cubic metres of usable water; about 39% of cultivated land is irrigated. Fisheries employ
nearly six million people, and India ranked sixth globally in fishing in 2010. India leads in milk, jute and pulses, and ranks second in rice, wheat, sugarcane,
cotton, groundnuts, fruit, vegetables and silk. It is a major cashew exporter, with over 600 processing units
</item 14>

<item 15>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 15>

<item 16>
India’s Eastern Coastal Plains lie between the Eastern Ghats and Bay of Bengal, from Tamil Nadu to West Bengal. About 100–130 km wide, they include the Utkal
Plains, Northern Circars and Coromandel Coast. The Mahanadi, Godavari, Krishna and Kaveri form major deltas; rainfall comes from both monsoons, and Odisha’s
Chilika Lake is a brackish lagoon.

Since independence, Indian place names have changed through local
</item 16>

<item 17>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 17>

<item 18>
Between 3,000 and 6,000 years ago, Indian farmers cultivated diverse crops, including oilseeds, pulses, cotton, fruits, and fenugreek. They had also
domesticated cattle, buffaloes, sheep, goats, pigs, and horses thousands of years ago. Some scientists believe agriculture spread across the Indian peninsula
10,000–3,000 years ago, beyond the fertile northern plains.
</item 18>

<item 19>
Ancient Indian agriculture included a Sanskrit classification of 12 land types, from fertile and barren to river-watered and rainfed. Rice may have been
domesticated near the Ganges by the sixth millennium BC; northwest India cultivated cereals and legumes even earlier. Evidence from 12 southern sites shows
diverse crops, including pulses, millets, wheat, barley, cotton and linseed. Some accounts trace agriculture to 9000 BC, followed by settled life and improved
tools. Double monso
</item 19>

<item 20>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 20>
=== END ITEM id=e36092fb98507258 ===
