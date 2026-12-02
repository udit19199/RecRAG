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

=== ITEM id=ba5bffa9fd840750 ===
Gold sentences and facts:
Sentence 0: The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
  Fact 0.0: The nineteenth season of Law & Order: Special Victims Unit premiered.
  Fact 0.1: The nineteenth season of Law & Order: Special Victims Unit premiered on September 27, 2017.

Retrieved items:
<item 1>
Law & Order: Special Victims Unit
2012 ( 2012 - 09 - 26 ) May 22 , 2013 ( 2013 - 05 - 22 ) N / A N / A 15 24 September 25 , 2013 ( 2013 - 09 - 25 ) May 21 , 2014 ( 2014 - 05 - 21 ) N / A N / A
16 23 September 24 , 2014 ( 2014 - 09 - 24 ) May 20 , 2015 ( 2015 - 05 - 20 ) N / A N / A 17 23 September 23 , 2015 ( 2015 - 09 - 23 ) May 25 , 2016 ( 2016 - 05
- 25 ) N / A N / A 18 21 September 21 , 2016 ( 2016 - 09 - 21 ) May 24 , 2017 ( 2017 - 05 - 24 ) N / A N / A 19 24 September 27 ,
</item 1>

<item 2>
Law & Order: Special Victims Unit
Gillian Hardwicke served as the SVU ADA during season twelve . In season thirteen , both Cabot and Novak returned as ADAs and since the beginning of season
fourteen , ADA Rafael Barba has been SVU 's prosecutor . In season 13 other big changes happened when Stabler left in the season twelve finale . Detectives Nick
Amaro and Amanda Rollins joined the team filling the void left by Stabler . Amaro brings empathy to his cases while dealing with a stressful home life , whilst
Rollins ' dogged persistence and instincts help her close cases , but her secrets could derail her career . In the current seasons the Manhattan SVU is now run
by Lieutenant Olivia Benson . Episodes ( edit ) Main article : List of Law & Order : Special Victims Unit episodes Law & Order : Special Victims Unit has
concluded its eighteenth season and has started its nineteenth season . Each season has aired on NBC and consists of 19 to 25 episodes , each lasting
approximately forty minutes ( sixty minutes including commercials ) . Season Episodes Originally aired Nielsen ratings First aired Last aired Rank Rating 22
September 20 ,
</item 2>

<item 3>
Law & Order: Special Victims Unit (season 19)
Law & Order : Special Victims Unit ( season 19 ) - wikipedia Law & Order : Special Victims Unit ( season 19 ) Jump to : navigation , search Law & Order :
Special Victims Unit ( season 19 ) Season 19 promotion cover Starring Mariska Hargitay Kelli Giddish Ice - T Peter Scanavino Raúl Esparza Country of origin
United States No. of episodes 9 Release Original network NBC Original release September 27 , 2017 ( 2017 - 09 - 27 ) -- present Season chronology ← Previous
Season 18 List of Law & Order : Special Victims Unit episodes The nineteenth season of Law & Order : Special Victims Unit premiered on September 27 , 2017 .
Michael Chernuchin , who had previously worked on Law & Order , Law & Order : Criminal Intent , and Chicago Justice took over from Rick Eid as showrunner . This
is also the first season since season twelve in 2010 - 2011 , that another Law & Order series -- Law & Order : True Crime - The Menendez Murders -- aired
alongside SVU on NBC .
</item 3>

<item 4>
Law & Order: Special Victims Unit
; least in Colorado and Utah '' . Note : Each U.S. network television season starts in late September and ends in late May ( with the exception of the second
and tenth season ) , which coincides with the completion of May sweeps . Season Time slot ( ET ) Episodes First aired Last aired TV season Rank Viewers ( in
millions ) Date Viewers ( in millions ) Date Viewers ( in millions ) Monday 9 : 00 pm ( Episodes 1 -- 9 ) Friday 10 : 00 pm ( Episodes 10 -- 22 ) 22 September
20 , 1999 ( 1999 - 09 - 20 ) 18.43 May 19 , 2000 ( 2000 - 05 - 19 ) 15.11 1999 -- 2000 No. 33 12.18 Friday 10 : 00 pm 21 October 20 , 2000 ( 2000 - 10 - 20 )
13.20 May 11 , 2001 ( 2001 - 05 - 11 ) 15.06 2000 -- 01 No.
</item 4>

<item 5>
Law & Order: Special Victims Unit
`` ' Law & Order : SVU ' Leaves New Jersey Over Nixed Tax Credit & May Move Into ' L&O ' Set '' . Deadline . Mail.com Media . Retrieved June 25 , 2010 . Jump up
^ Mitovich , Matt . `` Fall TV : NBC Announces Premiere Dates '' . TV Guide . Retrieved June 25 , 2009 . Jump up ^ Hibberd , James ( January 10 , 2010 ) . ``
NBC firms up post - ' Leno ' schedule '' . The Hollywood Reporter . Archived from the original on January 23 , 2010 . Retrieved January 22 , 2010 . Jump up ^ ``
Breaking News -- NBC Announces Updated Fall Schedule Premieres '' . The Futon Critic . July 30 , 2010 . Retrieved June 17 , 2012 . Jump up ^ Stanhope , Kate (
January 18 , 2011 ) . `` NBC Benches Law & Order : Los Angeles Following Cast Shake - Up '' . TV Guide . Retrieved June 17 , 2012 .
</item 5>

<item 6>
Law & Order: Special Victims Unit
During post-production of season 18 , following the announcement that SVU was renewed for a nineteenth season , it was revealed that Rick Eid departed the
series . He will be taking over another Dick Wolf / NBC series . Chicago P.D. It was announced on May 25 , 2017 that original Law & Order and Law & Order :
Criminal Intent showrunner Michael S. Chernuchin would be reprising his role starting on season nineteen . Chernuchin was also co-creator and executive
producing showrunner of Chicago Justice , another Wolf - related show that was canceled by NBC at the end of the 2016 -- 17 TV season . Filming ( edit ) SVU
shooting on location in Central Park at night Many exterior scenes of Law & Order : Special Victims Unit are filmed on location in New York City , Wolf 's
hometown , throughout all five of New York City 's boroughs . As the NYPD encounters varied law enforcement challenges on a daily basis , the backdrop provides
the writers a supply of ideal locations from which to choose . Fort Lee , New Jersey served as the filming location for Detective Elliot Stabler 's residence in
Queens , New York .
</item 6>

<item 7>
Law & Order: Special Victims Unit
Jump up ^ Otterson , Joe ( May 12 , 2017 ) . `` ' Law & Order : SVU ' Renewed for Season 19 , Showrunner Rick Eid Exits for ' Chicago PD ' '' . Variety .
Retrieved May 21 , 2017 . Jump up ^ `` NBC Announces Fall Premiere Dates for New 2017 - 18 Season '' . The Futon Critic . June 19 , 2017 . Retrieved June 19 ,
2017 . Jump up ^ Green and Dawn ( 2009 ) , p. 2 Jump up ^ Green and Dawn ( 2009 ) , pp. 10 -- 11 Jump up ^ Green and Dawn ( 2009 ) , p. 187 Jump up ^ Andreeva ,
Nellie ( November 23 , 2010 ) . `` ' Law & Order : SVU ' Show - runner Neal Baer Signs Big Overall Deal With CBS TV Studios '' . Deadline.com . Jump up ^
Ausiello , Michael ( April 11 , 2011 ) .
</item 7>

<item 8>
Law & Order: Special Victims Unit
56 7.30 15 24 September 25 , 2013 ( 2013 - 09 - 25 ) 9.58 May 21 , 2014 ( 2014 - 05 - 21 ) 6.39 2013 -- 14 No. 46 8.18 16 23 September 24 , 2014 ( 2014 - 09 -
24 ) 10.07 May 20 , 2015 ( 2015 - 05 - 20 ) 6.96 2014 -- 15 No. 52 8.71 17 23 September 23 , 2015 ( 2015 - 09 - 23 ) 8.27 May 25 , 2016 ( 2016 - 05 - 25 ) 7.19
2015 -- 16 No.
</item 8>

<item 9>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 9>

<item 10>
Law & Order: Special Victims Unit
The latest 5 episodes can be watched for free on NBC.com and the NBC app . Outside of SVOD and NBC platforms , all episodes can be found on electronic sell -
through platforms such as iTunes and Amazon Video . The show airs every Thursday night , on Network Ten in Australia , with a new episode usually followed by a
repeat and occasionally shows repeats on other nights . Ten 's digital channel One sometimes shows Seasons One - Three on Friday or Saturday nights , but is not
currently airing these seasons at the moment . From the 29th of August 2017 , Channel Nine started airing the first season at a late night slot , which it has
also done with the original Law & Order but stopped after the first episode . It is unknown if it will continue to air on Channel Nine . Season 19 premiered on
Network Ten on October 5th , 2017 at 9 : 40pm . Syndication ( edit ) As of September 2017 , the show is currently reran on fellow NBCUniversal network USA
Network , as well as Ion Television and local stations . The show also briefly ran on Syfy in 2006 .
</item 10>

<item 11>
Law & Order: Special Victims Unit
Jump up ^ Ausiello , Michael ( April 11 , 2011 ) . `` Scoop : NBC Taps New Law & Order : SVU Boss '' . TVLine . Jump up ^ Littleton , Cynthia ( March 13 , 2015
) . `` ' Law & Order : SVU ' Showrunner Warren Leight Sets Overall Deal with Sony TV ( EXCLUSIVE ) '' . Variety . Retrieved May 11 , 2015 . Jump up ^ Stanhope ,
Kate ( March 10 , 2016 ) . `` ' Law & Order : SVU ' Taps Flagship Series Vet as New Showrunner '' . The Hollywood Reporter . Retrieved March 20 , 2016 . Jump up
^ Andreeva , Nellie ( May 12 , 2017 ) . `` ' Law & Order : SVU ' Showrunner Rick Eid to Run ' Chicago P.D. ' Next Season '' . Deadline.com . Retrieved May 13 ,
2017 . Jump up ^ Otterson , Joe ( May 25 , 2017 ) .
</item 11>

<item 12>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 12>

<item 13>
Law & Order: Special Victims Unit
ET , where it stayed until the twelfth season . In the 12th season , SVU moved back to 9 : 00 p.m. to lead in the newest Law & Order spinoff , Law & Order : LA
, until it was pulled from the network in January 2011 to be retooled . SVU moved back to 10 : 00 p.m. on January 12 , 2011 , until the end of the 13th season .
With season 14 , SVU moved back to 9 : 00 p.m. after a two - hour season premiere event on September 26 , 2012 , a position the show has held since . Russian
adaptation ( edit ) In 2007 , the Russian production company Studio 2B purchased the rights to create an adaptation of Law & Order : Special Victims Unit for
Russian television . Titled Закон и порядок : отдел оперативных расследований ( Law & Order : Division of Field Investigation ) , the series stars Alisa Bogart
as Major Olga Bobrova .
</item 13>

<item 14>
Law & Order: Special Victims Unit
TVLine . Retrieved July 5 , 2011 . Jump up ^ Bryant , Adam ( September 1 , 2011 ) . `` Law & Order : SVU 's New Boss on Meloni 's Exit , the New Detectives and
Rejuvenating the Show '' . TV Guide . Retrieved June 6 , 2012 . Jump up ^ Keck , William ( October 26 , 2011 ) . `` Gilbert Gottfried to Annoy SVU Cast '' . TV
Guide . Retrieved June 21 , 2012 . Jump up ^ Kimberly Roots ( August 8 , 2017 ) . `` Law & Order SVU : Philip Winchester to Bring Chicago Justice Role to NY ''
. TVLine . Retrieved August 12 , 2017 . Jump up ^ Laura Hurley ( August 11 , 2017 ) . `` Law & Order : SVU Season 19 Is Adding Brooke Shields For A Big Role ''
. CinemaBlend . Retrieved August 11 , 2017 . Jump up ^ Stephen Battaglio ( August 10 , 2010 ) .
</item 14>

<item 15>
Law & Order: Special Victims Unit
ET for the first nine episodes , from September 20 through November 29 , 1999 . It was then shifted to Friday nights at 10 p.m. ET on January 7 , 2000 , and
remained in that time slot through the end of season four on May 16 , 2003 . Beginning with the season five premiere on September 23 , 2003 , SVU moved to
Tuesday nights at 10 : 00 p.m. ET . NBC airs repeats on Saturday nights at varying times and previous episodes are shown on the USA Network on varying days in
marathon blocks With the season eleven premiere on September 23 , 2009 , the series vacated its Tuesday 10 p.m. ET slot because NBC began a prime - time
weeknight Jay Leno series . The new time slot became Wednesday nights at 9 : 00 p.m. ET on NBC , with CTV still airing SVU on Tuesdays at 10 : 00 in Canada .
After the 2010 Winter Olympics on March 3 , 2010 , the time slot for SVU changed again to Wednesdays at 10 p.m.
</item 15>

<item 16>
Law & Order: Special Victims Unit
The first episode , `` Payback '' , premiered on NBC on September 20 , 1999 . Executive producers ( edit ) Executive producer Neal Baer left Law & Order : SVU
as showrunner at the end of season twelve , after eleven years ( seasons 2 -- 12 ) on the show , in order to sign a three - year deal with CBS Studios . Baer
was replaced by former Law & Order : Criminal Intent showrunner Warren Leight . In March 2015 , it was announced that Warren Leight signed a three - year deal
with Sony Pictures Television , that will allow him to work on SVU one more season , its seventeenth . Leight joined the show in season thirteen . It was
announced on March 10 , 2016 that original Law & Order veteran producer Rick Eid would take Leight 's place as showrunner starting in season 18 . Creator Dick
Wolf commented to The Hollywood Reporter , `` I 'm extremely pleased that Rick had decided to rejoin the family and hope that he will be here for years to come
. ''
</item 16>

<item 17>
Law & Order: Special Victims Unit
July 7 , 2014 . Retrieved July 14 , 2014 . Jump up ^ `` Top TV Shows For 1999 -- 2000 Season '' . Variety . Retrieved February 12 , 2012 . Jump up ^ `` Law &
Order : Special Victims Unit -- Series -- Episode List -- Season 2 '' . TV Tango . Retrieved June 10 , 2012 . Jump up ^ `` SpotVault -- Law & Order : SVU ( NBC
) -- 2000 -- 01 '' . Spot Vault . December 9 , 2011 . Retrieved March 4 , 2012 . Jump up ^ `` The Bitter End '' . Entertainment Weekly Published in issue No.
598 June 1 , 2001 . June 1 , 2001 . Retrieved February 12 , 2010 . Jump up ^ `` Law & Order : Special Victims Unit -- Series -- Episode List -- Season 3 '' . TV
Tango . Retrieved June 10 , 2012 .
</item 17>

<item 18>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 18>

<item 19>
Law & Order: Special Victims Unit
The show also briefly ran on Syfy in 2006 . International broadcast ( edit ) In Australia , Law & Order : SVU airs on Network Ten and Australia 's cable channel
Universal Channel ( formerly aired on TV1 which ceased to broadcast in December 2013 ) . In the UK `` Law & Order : SVU '' originally aired on the Hallmark
Channel ( which in 2012 became the Universal Channel ) with a terrestrial TV airing on Channel 5 in 2016 which then switched to Five USA . The UK is two and
half weeks behind the US . In Brazil , Law & Order : SVU also airs on Universal Channel , with weekdays episodes from past seasons and simultaneously , two
episodes after the original airing in the US . Law & Order : SVU is broadcast at 9.30 pm on Tuesdays on TV3 in New Zealand . Series 18 premiered on 11 April
2017 . References ( edit ) Notes ( edit ) Jump up ^ SVU Writers Room ( @ SVUWritersRoom ) ( 7 July 2016 ) . `` First cast read - through of # SVUSeason18 '' (
Tweet ) -- via Twitter .
</item 19>

<item 20>
Law & Order: Special Victims Unit (season 19)
Variety.com . Retrieved August 5 , 2017 . Jump up ^ Martin , Julie ( 2017 - 07 - 19 ) . `` # SVU19 # Day1 # InGoodHandspic.twitter.com/gJLjS7mjHh '' . @
JulieMartinSVU . Retrieved 2017 - 08 - 21 . ^ Jump up to : Stanhope , Kate ( August 30 , 2017 ) . `` ' Law & Order : SVU ' Season 19 to Tackle Charlottesville
Riots , Charlie Gard Case '' . The Hollywood Reporter . Retrieved August 31 , 2017 . Jump up ^ `` Fall TV Spoilers 2017 : Scoop on 35 + Returning Favorites '' .
TV Line . September 8 , 2017 . Retrieved September 9 , 2017 . Jump up ^ Harnick , Christopher ( October 4 , 2017 ) . `` Finally ! The Law and Order : SVU Change
Everyone -- Including Kelli Giddish -- Has Been Waiting For '' . E !
</item 20>
=== END ITEM id=ba5bffa9fd840750 ===

=== ITEM id=d824442247c980ad ===
Gold sentences and facts:
Sentence 0: The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar in 1901 CE , which started as Samvat 1958 . In Nepal , the new year begins with the first day of the month of Baishakh , which usually falls within the months of April -- May in the Gregorian calendar . The first day of the new year is passionately celebrated in a historical carnival that takes place every year in Bhaktapur , called Bisket Jatra.As before , from 2007 AD Nepal Sambat is recognized as the national calender .
  Fact 0.0: The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar.
  Fact 0.1: The Rana rulers made Vikram Samvat the official Hindu calendar in 1901 CE.
  Fact 0.2: Vikram Samvat started as Samvat 1958.
  Fact 0.3: In Nepal the new year begins on the first day of the month of Baishakh.
  Fact 0.4: Baishakh usually falls within April to May in the Gregorian calendar.
  Fact 0.5: The first day of the new year is passionately celebrated in a historical carnival called Bisket Jatra.
  Fact 0.6: The Bisket Jatra carnival takes place every year in Bhaktapur.
  Fact 0.7: As before, from 2007 AD, Nepal Sambat is recognized as the national calendar.
Sentence 1: Vikram Samvat ( Hindi : विक्रम सम्वत् , Nepali : विक्रम सम्वत् ) ( abbreviated as V.S. ( or VS ) or B.S. ( or BS ) ) ; Listen ( help info ) ) is the historical Hindu calendar of India and Nepal . It uses lunar months and solar sidereal year ( see : Vedic time keeping ) . It is used as the official calendar in Nepal .
  Fact 1.0: Vikram Samvat is written in Hindi as विक्रम सम्वत्.
  Fact 1.1: Vikram Samvat is written in Nepali as विक्रम सम्वत्.
  Fact 1.2: Vikram Samvat is abbreviated as V.S. or VS.
  Fact 1.3: Vikram Samvat is abbreviated as B.S. or BS.
  Fact 1.4: Vikram Samvat is the historical Hindu calendar of India and Nepal.
  Fact 1.5: Vikram Samvat uses lunar months.
  Fact 1.6: Vikram Samvat uses the solar sidereal year.
  Fact 1.7: Vikram Samvat is used as the official calendar in Nepal.

Retrieved items:
<item 1>
Vikram Samvat
BRILL . p. 103 . ISBN 90 - 04 - 18566 - 6 . Jump up ^ Falk and Bennett ( 2009 ) , pp. 197 - 215 . Jump up ^ `` Gujarat CM to exchange Diwali - New Year
greetings with people '' . 19 October 2014 . Retrieved 24 October 2014 . Jump up ^ Pancanga ( version 3.14 ) Jump up ^ On a Jain Statue in the Horniman Museum ,
F. Kielhorn , Journal of the Royal Asiatic Society of Great Britain and Ireland , 1898 , p. 101 - 102 Further reading ( edit ) Wikisource has the text of the
1911 Encyclopædia Britannica article Vikramaditya . Harry Falk and Chris Bennett ( 2009 ) . `` Macedonian Intercalary Months and the Era of Azes . '' Acta
Orientalia 70 , pp. 197 -- 215 . `` The Dynastic Art of the Kushan '' , John Rosenfield . `` Samvat '' . New International Encyclopedia . 1905 . ( hide )
Calendars Systems
</item 1>

<item 2>
Vikram Samvat
Converting Vikram Samvat to CE ( edit ) While an approximate conversion can be made by subtracting 56 or 57 , a precise computation requires identification of
the version of Vikam Samvat that was used : Year expired ( default ) or current Kartikadi ( older or western India ) or Chaitradi ( modern Northern India ) .
Kartikadi starts 7 months later in Kartika . Until 12th century Kartikadi year was common even in North India . Months Amanta ( south ) or Purminata ( North ) .
Amanta Chaitra Krishna Paksha is Purminata Vaishakh Krishna Paksha . For the Shukla Paksh , the month is the same . Software named Pancanga is available to make
the calculations . Thus the date Vikram 1208 ( Kartikadi , expired ) , Vaishakh Krishna 5 ( Purnimanta ) , Thursday , is equivalent to Vikram 1209 ( Chaitradi ,
expired ) , Chaitra Krishna 5 ( Amanta ) , and to Thursday March 27 , 1152 .
</item 2>

<item 3>
Vikram Samvat
In India , the reformulated Saka Calendar is officially used ( although not for computing the dates of the traditional festivals ) , although in the Hindi
version of the Preamble of the Constitution of India , the date of adoption of the constitution , 26 November 1949 , is presented in Vikram Samvat ( Margsheersh
Shukla Saptami Samvat 2006 ) . There have been calls for the Vikram Samvat to replace Saka as India 's official calendar . Contents ( hide ) 1 Divisions of a
year 1.1 Lunar metrics 2 History 2.1 Vikramaditya legends 2.2 Historicity of the legends 3 Culture 4 Converting Vikram Samvat to CE 5 See also 6 References 7
Further reading Divisions of a year ( edit ) The classical Vikram Samvat uses lunar months and solar sidereal years . Because 12 months do not match a sidereal
year exactly , correctional months ( adhika māsa ) are added , or occasionally subtracted ( kshaya masa ) .
</item 3>

<item 4>
Vikram Samvat
New International Encyclopedia . 1905 . ( hide ) Calendars Systems Lunar Lunisolar Solar In wide use Astronomical Bengali Chinese Ethiopian Gregorian Hebrew
Hindu Iranian Islamic ISO Unix time In more limited use Akan Armenian Assyrian Bahá'í ( Badí ' ) Balinese pawukon Balinese saka Berber Buddhist Burmese Chinese
Coptic Gaelic Germanic Heathen Georgian Hebrew Hindu or Indian Vikram Samvat Saka Igbo Iranian Jalali ( medieval ) Hijri ( modern ) Zoroastrian Islamic Fasli
Tabular Jain Japanese Javanese Korean Juche Kurdish Lithuanian Malayalam Mongolian Melanau Nanakshahi Nepal Sambat Nisg̱a'a Oromo Romanian Somali Sesotho Slavic
Slavic Native Faith Tamil Thai lunar solar Tibetan Vietnamese Xhosa Yoruba Types Runic Mesoamerican Long Count Calendar round Christian variants Julian Revised
Liturgical year Eastern Orthodox Saints Historical Attic Aztec Tonalpohualli Xiuhpohualli Babylonian Bulgar Byzantine Celtic Cham Culāsakaraj Egyptian
Florentine French Republican Germanic Greek Hindu Inca Macedonian Maya Haab ' Tzolk'in Muisca
</item 4>

<item 5>
Vikram Samvat
It occurs in mid-April each year , and coincides with the traditional new year in Assam , Bengal , Burma , Cambodia , Kerala , Kashmir , Manipur , Odisha ,
Punjab , Sri Lanka , Tamil Nadu and Thailand . In addition to Nepal , the Vikram Samvat calendar is also recognized in North and East India , and in Gujarat
among Hindus . In Buddhist communities , the month of Baishakh is associated with Vesak or Buddha 's Birthday . It commemorates the birth , Enlightenment and
passing of Gautama Buddha on the first full moon day in May , except in a leap year when the festival is held in June . Although this festival is not held on
the same day as Pahela Baishakh , the holidays typically fall in the same month ( Baishakh ) of the Bengali , Hindu , and Theravada Buddhist calendars , and are
related historically through the spread of Hinduism and Buddhism in South Asia . In Gujarat , the second day of Diwali is celebrated as the first day of the
Vikram Samvat calendar which is the first day of the month Kartik .
</item 5>

<item 6>
Vikram Samvat
See also ( edit ) Bikrami calendar Hindu calendars Vira Nirvana Samvat References ( edit ) Jump up ^ Richard Salomon ( 1398 ) . Indian Epigraphy : A Guide to
the Study of Inscriptions in Sanskrit , Prakrit , and the other Indo - Aryan Languages . Oxford University Press . pp. 181 -- 183 . ISBN 978 - 0 - 19 - 535666 -
3 . ^ Jump up to : Ashvini Agrawal ( 1989 ) . Rise and Fall of the Imperial Guptas . Motilal Banarsidass Publ . pp. 174 -- 175 . ISBN 978 - 81 - 208 - 0592 - 7
. Jump up ^ Encyclopedia of New Year 's Holidays Worldwide , William D. Crump , Publisher McFarland , 2014 p. 38 Jump up ^ `` Vikram Samvat should be declared
national calendar '' . The Free Press Journal . 15 February 2012 . Archived from the original on 26 April 2014 . Retrieved 28 March 2012 .
</item 6>

<item 7>
Vikram Samvat
According to Rudolf Hoernlé , the king responsible for this change was Yashodharman : Hoernlé also believed that he conquered Kashmir , and is same person as
the `` Harsha Vikramaditya '' mentioned in Kalhana 's Rajatarangini . Earlier , some scholars believed that the Vikrama Samavat corresponded to the Azes era of
the Indo - Scythian ( Śaka ) king King Azes . However , this was disputed by Robert Bracey following discovery of an inscription of Vijayamitra , which is dated
in two eras . The theory seems to be now thoroughly discredited by Falk and Bennett , who place the inception of the Azes era in 47 -- 46 BCE . Culture ( edit )
The traditional New Year of Vikram Samvat is one of the many festivals of Nepal , marked by parties , family gatherings , the exchange of good wishes , and
participation in rituals to ensure good fortune in the coming year .
</item 7>

<item 8>
Vikram Samvat
Republican Germanic Greek Hindu Inca Macedonian Maya Haab ' Tzolk'in Muisca Pentecontad Pisan Rapa Nui Roman calendar Rumi Soviet Swedish Turkmen By specialty
Holocene ( anthropological ) Proleptic Gregorian / Proleptic Julian ( historiographical ) Darian ( Martian ) Dreamspell ( New Age ) Discordian / Pataphysical (
surreal ) Proposals Calendar reform Hanke -- Henry Permanent International Fixed Pax Positivist Symmetry454 Tranquility World New Earth Time Fictional Discworld
Greyhawk Middle - earth Stardate Star Wars ( Galactic Standard Calendar ) Displays and applications Electronic Perpetual Wall Year naming and numbering
Terminology Era Epoch Regnal name Regnal year Year zero Systems Ab urbe condita Anno Domini / Common Era Anno Mundi Assyrian Before Present Chinese Imperial
Chinese Minguo Human Era Japanese Korean Seleucid Spanish Yugas Satya Treta Dvapara Kali Vietnamese List of calendars Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Vikram_Samvat&oldid=822253746 '' Categories : Specific calendars Nepali calendar Hindu calendar Memorials to
Vikramaditya Calendar eras
</item 8>

<item 9>
Vikram Samvat
The Shukla Paksha in both systems coincides , most festivals occur in the Shukla Paksha . The era is named after King Vikramaditya of India . The lunisolar
Vikram Samvat calendar is 56.7 years ahead ( in count ) of the solar Gregorian calendar . For example , the year 2074 VS began in 2017 CE and will end in 2018
CE . The Rana rulers of Nepal made Vikram Samvat the official Hindu calendar in 1901 CE , which started as Samvat 1958 . In Nepal , the new year begins with the
first day of the month of Baishakh , which usually falls within the months of April -- May in the Gregorian calendar . The first day of the new year is
passionately celebrated in a historical carnival that takes place every year in Bhaktapur , called Bisket Jatra.As before , from 2007 AD Nepal Sambat is
recognized as the national calender .
</item 9>

<item 10>
Vikram Samvat
Vikram Samvat - Wikipedia Vikram Samvat Jump to : navigation , search It has been requested that the title of this article be changed to Bikram Sambat . Please
see the relevant discussion on the discussion page . Do not move the page until the discussion has reached consensus for the change and is closed . It has been
suggested that Bikrami calendar be merged into this article . ( Discuss ) Proposed since October 2017 . Vikram Samvat ( Hindi : विक्रम सम्वत् , Nepali : विक्रम
सम्वत् ) ( abbreviated as V.S. ( or VS ) or B.S. ( or BS ) ) ; Listen ( help info ) ) is the historical Hindu calendar of India and Nepal . It uses lunar months
and solar sidereal year ( see : Vedic time keeping ) . It is used as the official calendar in Nepal . The Vikram Samvat has two alternative systems . It started
in 56 BCE in southern ( purnimanta ) and 57 -- 56 BCE in northern ( amanta ) systems of Hindu calendar .
</item 10>
=== END ITEM id=d824442247c980ad ===

=== ITEM id=1dda0cca4dedeed0 ===
Gold sentences and facts:
Sentence 0: Capital punishment in Australia has been abolished in all jurisdictions . Queensland abolished the death penalty in 1922 . Tasmania did the same in 1968 , the federal government abolished the death penalty in 1973 , with application also in the Australian Capital Territory and the Northern Territory . Victoria did so in 1975 , South Australia in 1976 , and Western Australia in 1984 . New South Wales abolished the death penalty for murder in 1955 , and for all crimes in 1985 . In 2010 , the federal government passed legislation prohibiting the re-establishment of capital punishment by any state or territory . Neither the Commonwealth nor any of the states will extradite or deport a prisoner to another jurisdiction if they will face the death penalty , and police co-operation with other countries which have the death penalty has been questioned .
  Fact 0.0: Capital punishment in Australia has been abolished in all jurisdictions.
  Fact 0.1: Queensland abolished the death penalty in 1922.
  Fact 0.2: Tasmania abolished the death penalty in 1968.
  Fact 0.3: The federal government abolished the death penalty in 1973.
  Fact 0.4: The federal abolition of the death penalty in 1973 applied in the Australian Capital Territory.
  Fact 0.5: The federal abolition of the death penalty in 1973 applied in the Northern Territory.
  Fact 0.6: Victoria abolished the death penalty in 1975.
  Fact 0.7: South Australia abolished the death penalty in 1976.
  Fact 0.8: Western Australia abolished the death penalty in 1984.
  Fact 0.9: New South Wales abolished the death penalty for murder in 1955.
  Fact 0.10: New South Wales abolished the death penalty for all crimes in 1985.
  Fact 0.11: In 2010, the federal government passed legislation prohibiting the re-establishment of capital punishment by any state or territory.
  Fact 0.12: The Commonwealth will not extradite a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.13: No state will extradite a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.14: The Commonwealth will not deport a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.15: No state will deport a prisoner to another jurisdiction if the prisoner will face the death penalty.
  Fact 0.16: Police co-operation with other countries which have the death penalty has been questioned.

Retrieved items:
<item 1>
Capital punishment in Australia
Archived from the original on 11 May 2015 . Capital punishment Retentionist countries Afghanistan Bahamas Bangladesh Belarus Botswana China Cuba Egypt India
Indonesia Iran Iraq Jamaica Japan Jordan Lebanon Malaysia Nigeria North Korea Pakistan Saint Kitts and Nevis Saudi Arabia Singapore Somalia Syria Taiwan
Thailand United Arab Emirates United States Vietnam Yemen Abolitionist in practice countries Kenya Laos Maldives Russia South Korea Sri Lanka Tajikistan Tonga
Abolitionist for ordinary crimes only Brazil Guatemala Israel Abolitionist countries Armenia Australia Austria Azerbaijan Belgium Bhutan Bulgaria Canada Croatia
Cyprus Denmark Estonia Finland France Germany Greece Hungary Ireland Italy Latvia Liechtenstein Lithuania Luxembourg Macedonia Mexico Mongolia Netherlands New
Zealand Norway Philippines Poland Portugal Romania San Marino Serbia South Africa Spain Suriname Sweden Switzerland Turkey Ukraine United Kingdom Uzbekistan
Venezuela Current methods Hanging Shooting / firing squad Lethal injection Electrocution Gas inhalation Beheading Stoning Crucifixion Ancient methods Bestiarii
Damnatio ad bestias Blood eagle Blowing from a gun Brazen bull Boiling Breaking wheel Burial Burning Crushing Disembowelment Dismemberment Drowning Republican
marriage Elephant Falling Flaying Garrote Hanged ,
</item 1>

<item 2>
Capital punishment in Australia
1993 54 36 10 August 1995 53 36 11 November 2005 27 66 7 December 2005 25 69 6 August 2009 23 64 13 In 2014 another public opinion survey was conducted by Roy
Morgan Research where responders were given the question : `` If a person is convicted of a terrorist act in Australia which kills someone should the penalty be
death ? '' The surveyors conducted the poll with a cross-section of 1,307 Australians . The poll showed a small majority of Australians ( 52.5 % ) favoured the
death penalty for deadly terrorist acts in Australia while 47.5 % did n't . This was a significant increase from 2009 when only 23 % of Australians supported
the death penalty being imposed for convicted murderers . References ( edit ) Notes ^ Jump up to : `` Death penalty dead and buried '' . The Age . Melbourne .
11 March 2010 . Jump up ^ `` AFP Governance : AFP National Guideline on international police - to - police assistance in death penalty situations '' ( PDF ) .
Australian Federal Police .
</item 2>

<item 3>
Capital punishment in Australia
During the 19th century , these crimes saw about 80 people hanged each year throughout Australia . Before and after federation , each state made its own
criminal laws and punishments . For a full list see : Main article : List of people legally executed in Australia Commonwealth ( edit ) In 1973 the Death
Penalty Abolition Act 1973 of the Commonwealth abolished the death penalty for federal offences . It provided in Section 3 that the Act applied to any offence
against a law of the Commonwealth , the Territories or under an Imperial Act , and in s . 4 that `` ( a ) person is not liable to the punishment of death for
any offence '' . No executions were carried out under the bridge of the federal government and the passage of the Death Penalty Abolition Act 1973 saw the death
penalty replaced with life imprisonment as their maximum punishment . Since the Commonwealth effects of utilising this Act no more individuals have been exposed
to the death penalty and it is now replaced with life imprisonment . On 11 March 2010 Federal Parliament passed laws that prevent the death penalty from being
reintroduced by any state or territory in Australia .
</item 3>

<item 4>
Capital punishment in Australia
Northern Territory ( edit ) Aborigines who lived in the Northern Territory came under the European law of Australia even though they did not have any contact
with the government . There were several outcries over Aborigines receiving mandatory death sentences for murder , leading to the passage of the Crimes
Ordinance 1934 which allowed for discretionary sentences when both the accused and the victim were Aboriginal . The last execution was a double hanging in 1952
, and the death penalty was abolished 1973 . Public opinion ( edit ) In Australia capital punishment was banned on a state - by - state basis through the 20th
century . Despite the ban , polls have indicated varying support for the reintroduction of the practice . A 2005 Bulletin poll showed that most Australians
supported capital punishment . The Australian National University 's 2007 Electoral Survey found that 44 per cent of people thought the death penalty should be
reintroduced , while only 38 per cent disagreed . In the recent case of the Bali bombers , then prime minister John Howard stated that Australians expected
their execution by Indonesia . On occasion the issue of capital punishment is published in the media or is subject to media and public support and scrutiny .
</item 4>

<item 5>
Capital punishment in Australia
New South Wales was the last Australian State to formally abolish the death penalty for all crimes . Victoria ( edit ) Old Melbourne Gaol gallows Victoria 's
first executions occurred in 1842 when two Aboriginal men , Tunnerminnerwait and Maulboyheenner , were hanged outside the site of the Melbourne Gaol for the
killing of two whalers in the Westernport district . Ronald Ryan was the last man executed at Pentridge Prison and in Australia . Ryan was hanged on 3 February
1967 after being convicted of the shooting death of a prison officer during a prison escape from Pentridge Prison , Coburg , Victoria in 1965 . Ryan was the
last of 186 executions . Victoria was also the state of the last woman executed in Australia . Jean Lee was hanged in 1951 . She was accused of being an
accomplice in the murder of 73 - year - old William ( ' Pop ' ) Kent . She , along with her accomplices were executed on 19 February 1951 .
</item 5>

<item 6>
Capital punishment in Australia
Elizabeth Woolcock , the only woman ever to have been executed under South Australian law , was hanged on 30 December 1873 . Her body was not released to the
family and was buried between the inner and outer walls of the prison , identified by a number and the date of the execution . In 1976 , the Criminal Law
Consolidation Act was modified so that the death sentence was changed to life imprisonment . Tasmania ( edit ) In the early days of colonial rule Tasmania ,
then known as Van Diemen 's Land , was the site of penal transports . Mary McLauchlan was convicted in 1830 for infanticide ; she was sentenced to both death
and dissection . She was the first woman to be hanged in Tasmania . The last execution was in 1946 , that of serial murderer and rapist Frederick Thompson . The
death penalty was abolished in 1968 . Australian capital Territory ( edit ) No executions were carried out in the Australian Capital Territory , where federal
legislation abolished capital punishment in 1973 .
</item 6>

<item 7>
Capital punishment in Australia
Most occasions where capital punishment is brought up in the media , it is regarding current cases of intense media coverage regarding murder , rape and in
extreme circumstances such as terrorism . On various occasions , the media and public express support for capital punishment for the most heinous of crimes
including mass murder such as in the cases of the Milat Backpacker Murders and the Bryant Port Arthur massacre , in which a total of 42 people were killed
stirring strong emotions as to whether or not to reintroduce the death penalty . A similar surge in public support for reintroduction occurred when Lindy
Chamberlain was convicted of murdering her baby Azaria in 1982 , although it was subsequently shown that she was not guilty . This miscarriage of justice has
been used as a powerful example of the risks of the death penalty . However , no person of significant stature or influence has advocated the death penalty for
quite some time since the last execution in 1967 . The death penalty was completely abolished in Australia with the Crimes Legislation Amendment ( Torture
Prohibition and Death Penalty Abolition ) Bill 2009 passing the Australian Senate without amendments in March 2010 .
</item 7>

<item 8>
Capital punishment in Australia
Jump up ^ Biography -- Jean Lee -- Australian Dictionary of Biography . Adb.anu.edu.au . Retrieved on 2012 - 09 - 10 . Jump up ^ `` Prisoner hanged '' . Sydney
Morning Herald . 27 September 1932 . p. 10 . Retrieved 3 December 2017 . Jump up ^ `` Leonski executed '' . Daily Advertiser . Wagga Wagga , NSW. 10 November
1942 . p. 1 . Retrieved 3 December 2017 . Jump up ^ Executions in the State of Victoria ned kelly Archived 8 October 2011 at the Wayback Machine ...
kellycountry2000.com . Jump up ^ ' Queensland Executions ' Archived 13 June 2015 at the Wayback Machine. , Boggo Road Gaol Historical Society . Jump up ^ Dawson
, Christopher , `` A Pit of Shame : The Executed Prisoners of Boggo Road '' Archived 13 June 2015 at the Wayback Machine. , Inside History , Brisbane , 2005 .
Jump up ^ Sentenced at Birth .
</item 8>

<item 9>
Capital punishment in Australia
The last death sentence was given in August 1984 , when Brenda Hodge was sentenced to death by Western Australia ( and subsequently had her sentence commuted to
life imprisonment ) . Contents ( hide ) 1 History 1.1 Commonwealth 1.2 New South Wales 1.3 Victoria 1.4 Queensland 1.5 Western Australia 1.6 South Australia 1.7
Tasmania 1.8 Australian Capital Territory 1.9 Northern Territory 2 Public opinion 3 References 4 External links History ( edit ) Death sentences were carried
out under Aboriginal customary law , either directly or through sorcery . In some cases the condemned could be denied mortuary rites . The first executions
carried out under European law in Australia took place in Western Australia in 1629 , when Dutch authorities hanged the mutineers of the Batavia . Capital
punishment had been part of the legal system of Australia since British settlement and during the 19th century , crimes that could carry a death sentence
included burglary , sheep stealing , forgery , sexual assaults , murder and manslaughter , and there is one reported case of someone being executed for `` being
illegally at large '' .
</item 9>

<item 10>
Capital punishment in Australia
Neither the Commonwealth nor any of the states will extradite or deport a prisoner to another jurisdiction if they will face the death penalty . A recent case
involving this was the case of American Gabe Watson , who was convicted of the manslaughter of his wife in North Queensland , and faced capital murder charges
in his home state of Alabama . His deportation was delayed until the government received assurances that he would not be executed if found guilty . New South
Wales ( edit ) The last execution in New South Wales was carried out on 24 August 1939 , when John Trevor Kelly was hanged at Sydney 's Long Bay Correctional
Centre for the murder of Marjorie Constance Sommarlad . New South Wales abolished the death penalty for murder in 1955 , but retained it as a potential penalty
for treason , piracy , and arson in naval dockyards until 1985 . New South Wales was the last Australian State to formally abolish the death penalty for all
crimes .
</item 10>

<item 11>
Capital punishment in Australia
The last sentence of death in Western Australia ( indeed anywhere in Australia ) was passed in 1984 , but the female killer ( Brenda Hodge ) in question had her
sentence commuted to imprisonment for life , as was customary by this stage . Capital punishment was formally removed from the statutes of the state with the
passage of the Acts Amendment ( Abolition of Capital Punishment ) Act 1984 . South Australia ( edit ) The Adelaide Gaol was the site of forty - four hangings ,
from Joseph Stagg on 18 November 1840 to Glen Sabre Valance , murderer and rapist , on 24 November 1964 and three executions also occurred at Mount Gambier Gaol
. Two Ngarrindjeri men were controversially executed by hanging along the Coorong on 22 August 1840 , after a drumhead court - martial conducted by Police
Commissioner O'Halloran on the orders of Governor George Gawler . The men were found to be guilty of murdering the twenty - five survivors of the shipwreck
Maria a few months before .
</item 11>

<item 12>
Capital punishment in Australia
She , along with her accomplices were executed on 19 February 1951 . Victoria would not carry out another execution until 16 years later when it became the last
state to carry out an execution in 1967 with Ronald Ryan . Not all those executed were murderers . Albert McNamara was hanged for arson in 1902 and David
Bennett , hanged in 1932 , was convicted of raping a four - year - old girl . The number includes the triple murderer Edward Leonski , executed by the U.S. Army
in 1942 . The beam used to execute the condemned prisoner was removed from Old Melbourne Gaol and installed in D Division at Pentridge Prison by the condemned
child rapist David Bennett . It was used for all 10 Pentridge hangings . After Victoria abolished capital punishment in 1975 the beam was removed and put into
storage . It was reinstalled at the Old Melbourne Gaol in August 2000 . Queensland ( edit ) A total of 94 people were hanged in the Moreton Bay / Queensland
region from 1830 until 1913 .
</item 12>

<item 13>
Capital punishment in Australia
Capital punishment in Australia - wikipedia Capital punishment in Australia Jump to : navigation , search Capital punishment in Australia has been abolished in
all jurisdictions . Queensland abolished the death penalty in 1922 . Tasmania did the same in 1968 , the federal government abolished the death penalty in 1973
, with application also in the Australian Capital Territory and the Northern Territory . Victoria did so in 1975 , South Australia in 1976 , and Western
Australia in 1984 . New South Wales abolished the death penalty for murder in 1955 , and for all crimes in 1985 . In 2010 , the federal government passed
legislation prohibiting the re-establishment of capital punishment by any state or territory . Neither the Commonwealth nor any of the states will extradite or
deport a prisoner to another jurisdiction if they will face the death penalty , and police co-operation with other countries which have the death penalty has
been questioned . The last execution in Australia took place in 1967 , when Ronald Ryan was hanged in Victoria . Between Ryan 's execution in 1967 and 1984 ,
several more people were sentenced to death , but had their sentences commuted to life imprisonment .
</item 13>

<item 14>
Capital punishment in Australia
Jump up ^ Helen MacDonald ( 2005 ) . Human remains : Dissection and Its Histories . Yale University Press . ISBN 978 - 0 - 300 - 11699 - 1 . Jump up ^ `` Two
executed '' . Northern Standard . Darwin , NT. 8 August 1952 . p. 1 . Retrieved 3 December 2017 . Jump up ^ Williams , George ( 2 March 2010 ) . `` No death
penalty , no shades of grey '' . Sydney Morning Herald . Retrieved 3 December 2017 . Jump up ^ Australians expect Bali bomber executions , says PM By Sarah
Smiles Canberra and Mark Forbes , 13 October 2007 , Brisbane Times Jump up ^ Death penalty dead and buried as Parliament bans it for good . Herald Sun ( 2010 -
03 - 12 ) . Jump up ^ `` Australians say penalty for murder should be Imprisonment ( 64 % ) rather than the Death Penalty ( 23 % ) '' , Roy Morgan Research , 27
August 2009 . Retrieved 24 April 2017 .
</item 14>

<item 15>
Capital punishment in Australia
Retrieved 24 April 2017 . Jump up ^ `` Small majority of Australians favour the death penalty for deadly terrorist acts in Australia '' . Roy Morgan . Melbourne
, Vic. : Roy Morgan Research Ltd. 19 September 2014 . Retrieved 3 December 2017 . Sources ^ Death Penalty Abolition Act 1973 Capital Punishment from the
Fremantle Prison site Trends & Issues in Crime and Criminal Justice No. 3 : Capital punishment from the Australian Institute of Criminology Dhakiyarr Wirrpanda
-- Appeal for Justice `` Capital Punishment '' speech by The Ian Callinan , Justice of the High Court of Australia The History of Correctional Services in South
Australia External links ( edit ) `` List of Executions in the State of Victoria '' . Archived from the original on 8 October 2011 . `` The Death Penalty (
Queensland ) '' . Life & Death in the Sunshine State . Archived from the original on 11 May 2015 .
</item 15>

<item 16>
Capital punishment in Australia
The last person hanged was Ernest Austin , for the rape and murder of an 11 - year - old girl . Only one woman was hanged , Ellen Thompson ( 1887 ) . She was
convicted of murdering her husband with the help of her lover . In 1922 Queensland became the first part of the British Commonwealth to abolish the death
penalty . Western Australia ( edit ) In Western Australia , the first legal executions were under Dutch VOC law on 2 October 1629 on Long Island , Houtman
Abrolhos ( near Geraldton ) , when Jeronimus Corneliszoon and six others were hanged as party to the murder of 125 men , women and children . Following British
colonization , between 1833 and 1855 executions by firing squad and hanging were performed at a variety of places , often at the site of the offence . Even with
the construction of the new Perth Gaol in 1855 as the main execution site in the state , executions were also carried out at various country locations until
1900 .
</item 16>

<item 17>
Capital punishment in Australia
wikipedia.org/w/index.php?title=Capital_punishment_in_Australia&oldid=834347060 '' Categories : Capital punishment by country Law enforcement in Australia Death
in Australia 1967 disestablishments in Australia Human rights in Australia Legal history of Australia 1984 disestablishments in Australia 1629 establishments in
Australia Hidden categories : Webarchive template wayback links Use dmy dates from February 2011 All articles with unsourced statements Articles with unsourced
statements from October 2017 Talk Contents About Wikipedia മലയാളം Svenska Edit links This page was last edited on 5 April 2018 , at 06 : 58 . About Wikipedia
</item 17>

<item 18>
Capital punishment in Australia
Australian Federal Police . Retrieved 3 December 2017 . Jump up ^ Finlay , Lorraine ( March 2011 ) . `` Exporting the Death Penalty ? Reconciling International
Police Cooperation and the Abolition of the Death Penalty in Australia '' ( pdf ) . Sydney Law Review . 33 ( 1 ) : 95 -- 117 . ISSN 0082 - 0512 . Retrieved 3
December 2017 . Jump up ^ Traditional Aboriginal Law and Punishment Archived 6 March 2009 at the Wayback Machine . -- Part V -- Aboriginal Customary Law and the
Criminal Justice System , Law Reform Commission of Western Australia -- Aboriginal Customary Laws Discussion Paper Jump up ^ `` British Justice '' . Museum
Victoria Australia . Retrieved 14 March 2017 . Jump up ^ The Hanging of Ronald Ryan : 40 Years Later Archived 28 December 2007 at the Wayback Machine ...
Cosmos.bcst.yahoo.com ( 2009 - 08 - 27 ) . Retrieved on 2012 - 09 - 10 . Jump up ^ Biography -- Jean Lee -- Australian Dictionary of Biography .
</item 18>

<item 19>
Capital punishment in Australia
In 2009 a public opinion survey was conducted by Roy Morgan Research where responders were given the question : `` In your opinion , should the penalty for
murder be death or imprisonment ? '' The surveyors conducted the poll for people from 14 and onwards in age with around 687 people completing the survey for
publication . The results of the poll are as follows : Date Death penalty % Imprisonment % Undecided % December 1947 67 24 9 February 1953 68 24 8 April 1962 53
37 10 November 1975 40 43 17 October 1980 43 40 17 January 1986 43 41 16 July 1986 44 40 16 July 1987 49 37 14 February 1989 52 34 14 February 1990 53 35 12
June 1990 51 35 14 May 1992 46 39 15 May .
</item 19>

<item 20>
Capital punishment in Australia
In 1886 the Fremantle Prison was handed over to the colonial government as the colony 's major prison ; from 1889 43 men ( and 1 woman , Martha Rendell ) were
hanged there . The first execution under British law was that of Midgegooroo , who on 22 May 1833 was executed by firing squad while bound to the door of the
original Perth Gaol . John Gavin , a Parkhurst apprentice , was the first British settler to be executed in Western Australia . In 1844 he was hanged for murder
at the Fremantle Round House , at the age of fifteen . Bridget Larkin was the first woman to be executed in Western Australia , for the murder of John Hurford ,
in 1855 . The last execution was that of Eric Edgar Cooke on 26 October 1964 at Fremantle Prison . Cooke had been convicted on one count of murder , but
evidence and his confessions suggested he had committed many more .
</item 20>
=== END ITEM id=1dda0cca4dedeed0 ===

=== ITEM id=945fc7b589e28433 ===
Gold sentences and facts:
Sentence 0: Rosyth Dockyard is a large naval dockyard on the Firth of Forth at Rosyth, Fife, Scotland, owned by Babcock Marine, which formerly undertook refitting of Royal Navy surface vessels and submarines.
  Fact 0.0: Rosyth Dockyard is a large naval dockyard
  Fact 0.1: Rosyth Dockyard is on the Firth of Forth
  Fact 0.2: Rosyth Dockyard is at Rosyth, Fife, Scotland
  Fact 0.3: Rosyth Dockyard is owned by Babcock Marine
  Fact 0.4: Rosyth Dockyard formerly undertook refitting of Royal Navy surface vessels
  Fact 0.5: Rosyth Dockyard formerly undertook refitting of Royal Navy submarines
Sentence 1: The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.
  Fact 1.0: The Queen Elizabeth class is a class of two aircraft carriers
  Fact 1.1: The Queen Elizabeth class aircraft carriers belong to the United Kingdom's Royal Navy

Retrieved items:
<item 1>
HMS Illustrious (87)
Her aircraft attacked several targets in the Japanese-occupied Dutch East Indies over the following year before "Illustrious" was transferred to the newly
formed British Pacific Fleet (BPF).

 The carrier participated in the early stages of the Battle of Okinawa until mechanical defects arising from accumulated battle damage became so severe that she
was ordered home early for repairs in May 1945.
</item 1>

<item 2>
HMS Queen Elizabeth March
"HMS Queen Elizabeth March", composed by WO2 bandmaster John Morrish RM, was the winning composition for the 2012 Royal Marines Band Service March Competition,
sponsored by the Aircraft Carrier Alliance.

 The march was written for the first of the new generation, of Royal Navy Queen Elizabeth-class aircraft carriers.
</item 2>

<item 3>
HMS Diomede served between the wars and captured German blockade runner Idarwald in WWII before conversion to a Rosyth training ship and scrapping in 1946.
Rosyth is now a Queen Elizabeth-class carrier integration site; its Goliath crane lifts 1,000 tonnes. A 2012 Royal Marines march commemorated the carrier class,
whose two ships were planned for service from 2017/2020. The text also covers carrier development and losses, China’s catapult-equipped
</item 3>

<item 4>
HMS Illustrious (87)
HMS "Illustrious" was the lead ship of her class of aircraft carriers built for the Royal Navy before World War II.

 Her first assignment after completion and working up was with the Mediterranean Fleet, in which her aircraft's most notable achievement was sinking one Italian
battleship and badly damaging two others during the Battle of Taranto in late 1940.

 Two months later the carrier was crippled by German dive bombers and was repaired in the United States.

 After sustaining damage on the voyage home in late 1941 by a collision with her sister ship "Formidable" , "Illustrious" was sent to the Indian Ocean in early
1942 to support the invasion of Vichy French Madagascar (Operation Ironclad).

 After returning home in early 1943, the ship was given a lengthy refit and briefly assigned to the Home Fleet.

 She was transferred to Force H for the Battle of Salerno in mid-1943 and then rejoined the Eastern Fleet in the Indian Ocean at the beginning of 1944.
</item 4>

<item 5>
Rosyth railway station
Rosyth railway station serves the town of Rosyth in Fife, Scotland.

 The station is managed by Abellio ScotRail and lies on the Fife Circle Line, 23.6 km north of Edinburgh Waverley .

 It was opened in 1917 by the North British Railway (as "Rosyth Halt") to serve the nearby naval dockyard.
</item 5>

<item 6>
Rosyth station, opened in 1917 as Rosyth Halt, serves Fife’s naval dockyard on the Fife Circle Line. British Class 159 trains, converted from Class 158s at
Rosyth Dockyard, served Waterloo–Exeter express routes. Shaver (founded 1880, Portland) and Marquette (Paducah) are marine freight firms; Merchants (1905–29)
and Kitsap County (founded 1898) operated
</item 6>

<item 7>
Queen Elizabeth-class aircraft carrier
The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.

 The first,  , was named on 4 July 2014, with her ship commissioning planned for 2017, and an initial operating capability expected in 2018.

 The second, HMS "Prince of Wales" , is scheduled to be launched around Summer 2017, followed by commissioning in 2020 and service thereafter.

 On 5 September 2014, at the NATO 2014 Wales summit, the Prime Minister David Cameron announced that the second carrier would be brought into service, ending
years of uncertainty surrounding its future.

 This was confirmed by the November 2015 Government Strategic Defence Review, with both carriers entering service, one being available at any time.
</item 7>

<item 8>
RAAF Base Amberley
Amberley was one of only two airfields in Australia (the other being Darwin International Airport) that were listed as a Transoceanic Abort (TOA) landing site
for the Space Shuttle.

 Amberley is currently undergoing a A$64 million dollar re-development program.

 The RAAF has plans to have Amberley operating as its "superbase" with flights of F/A-18F Super Hornets, F-35 Lightning II, KC-30A, C-17 Globemaster.

 No. 35 Squadron (Operating C-27J Spartan) is planned to move to the base from RAAF Base Richmond after it is fully equipped with the C-27J.
</item 8>

<item 9>
List of sunken aircraft carriers
With the advent of heavier-than-air flight, the aircraft carrier has become a decisive weapon at sea.

 In 1911 aircraft began to be successfully launched and landed on ships with the successful flight of a Curtiss Pusher aboard the USS "Pennsylvania".

 The British Royal Navy pioneered the first aircraft carrier as floatplanes, as flying boats under performed compared to traditional land based aircraft.

 The first true aircraft carrier was the HMS "Argus" , launched in late 1917 with a complement of 20 aircraft, a flight deck of 550 ft and 68 ft wide.

 The last aircraft carrier sunk in wartime was the Japanese carrier "Amagi", in Kure Harbour in July 1945.

 The greatest loss of life was the 2,046 killed on the "Akitsu Maru"—a converted passenger liner with a small flight deck, carrying the Imperial Japanese Army's
64th Infantry Regiment.
</item 9>

<item 10>
HMS Monmouth
Seven ships of the Royal Navy have been named HMS "Monmouth".

 Monmouth was the name of a castle and is now the name of a town in Wales; the name also recognises James Scott, 1st Duke of Monmouth, the "Black Duke".

 The first HMS "Monmouth" was named after the town but whilst the second one was being used the Monmouth Rebellion took place and this caused some concern to
the crew.

 Since that time, all of "Monmouth"s have had their names painted in black and the name and the crest are covered because of the shame of the Duke of Monmouth's
execution.

 Today the officers of the latest HMS "Monmouth" carry black handkerchiefs and the ship is known as the Black Duke.

 However the town of Monmouth still gives the freedom of the town to the ship's crew and talks of the "enduring link" between the town and the ship.
</item 10>

<item 11>
The entries span UK transport, places, churches and heritage: Rosyth station serves the naval dockyard; Wood Green and Hounsfield Heights/Briar Hill are
described, as are West Midlands railways and Black Country attractions. Church histories include St Paul’s London and Rockhampton, Guildford Cathedral, York
Minster, and churches in Karlsøy, Manhattan, Istanbul, Ballston Spa and Iowa City. Other subjects include marine-freight firms, City Cruises, London landmarks,
ecc
</item 11>

<item 12>
Rosyth Dockyard
Rosyth Dockyard is a large naval dockyard on the Firth of Forth at Rosyth, Fife, Scotland, owned by Babcock Marine, which formerly undertook refitting of Royal
Navy surface vessels and submarines.

 Before its privatisation in the 1990s it was formally the Royal Naval Dockyard Rosyth.

 Its primary role is now as integration site for the Royal Navy's newest aircraft carriers - the "Queen Elizabeth"-class.
</item 12>

<item 13>
Type 002 aircraft carrier
The Type 002 aircraft carrier is a second generation Chinese aircraft carrier design.

 The ship will be the first Chinese aircraft carrier to be equipped with a catapult.

 According to the latest report, the construction of this carrier has been rescheduled for a decision on the catapults, where the latest competition results
suggested that steam catapults will be used in the Type 002 aircraft carrier.

 The addition of aircraft catapult will give China the ability to launch various fixed wing support aircraft like airborne early warning (AEW) and carrier
onboard delivery aircraft.

 Fighters can also be launched at full combat load and reach its full potential unlike current Type 001 aircraft carriers operated by Chinese navy.
</item 13>

<item 14>
DFDS
DFDS is Northern Europe's largest shipping and logistics company.

 The company's name is an abbreviation of Det Forenede Dampskibs-Selskab (literally "The United Steamship Company").

 DFDS was founded in 1866, when C.F. Tietgen merged the three biggest Danish steamship companies of that day.
</item 14>

<item 15>
HMS Diomede (D92)
HMS "Diomede" was a "Danae"-class cruiser of the Royal Navy.

 Constructed at Vickers Armstrong, Barrow, she was constructed too late to take part in World War I and was consequently completed at the Royal Dockyard,
Portsmouth.

 Between the wars, she served on the China Station, Pacific waters, East Indies Waters and from 1936 onwards, in reserve.

 In World War II she performed four years of arduous war duty, during which time she captured the German blockade runner "Idarwald" .

 Between 22 July 1942 and 24 September 1943 she was converted to a training ship at Rosyth Dockyard.

 In 1945 she was placed in reserve and scrapped a year later.
</item 15>

<item 16>
City Cruises
City Cruises is a public limited company that operates scheduled public sightseeing cruises on the River Thames in London, serving Westminster, London Eye,
Tower and Greenwich piers every day throughout the year.

 It operates the services mainly using purpose-built wheelchair-accessible 'RiverLiner' vessels, which have a large open top deck and enclosed lower saloon with
panoramic windows and bars, backed up by some ex-Paris single-deck conservatory-style sightseeing boats.

 The company also owns a number of other boats with which it provides a variety of private charter and waterage services on the River Thames.

 City Cruises owns the London Showboat brand, under which it operates an evening dinner, cabaret and dance cruise from Westminster Pier throughout the year, and
also owns and operates the Restaurant Ship Hispaniola, which is permanently moored alongside Victoria Embankment close to Embankment Underground station in
central London.
</item 16>

<item 17>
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
</item 17>

<item 18>
HMS Prince of Wales (R09)
HMS "Prince of Wales" is the second "Queen Elizabeth"-class aircraft carrier under construction for the Royal Navy, with plans for active service from 2020.

 She is the seventh Royal Navy ship to have the name HMS "Prince of Wales".

 Construction of the ship began in 2011 at Rosyth Dockyard and in April 2016, was said to be around 80% structurally complete.
</item 18>

<item 19>
Goliath (Rosyth)
Goliath is a crane in Rosyth Dockyard, Scotland, with a lift capacity of 1000 t , the largest in Britain.
</item 19>

<item 20>
St Vincent-class battleship
The "St Vincent"-class battleships were a group of three dreadnought battleships built for the Royal Navy in the first decade of the 20th century.

 The sister ships spent their entire careers assigned to the Home and Grand Fleets. Aside from participating in the Battle of Jutland in May 1916 and the
inconclusive Action of 19 August several months later, their service during the First World War generally consisted of routine patrols and training in the North
Sea.

 "Vanguard" was destroyed in 1917 by a magazine explosion with the near total loss of her crew.

 The remaining pair were obsolete by the end of the war in 1918, and spent their remaining time either in reserve or as training ships before being sold for
scrap in the early 1920s.
</item 20>
=== END ITEM id=945fc7b589e28433 ===
