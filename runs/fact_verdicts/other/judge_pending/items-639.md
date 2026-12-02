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

=== ITEM id=dbcf53456bcf8ca2 ===
Gold sentences and facts:
Sentence 0: 12 -- Bart Cummings ( 1965 , 1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 )
  Fact 0.0: Bart Cummings has 12 Melbourne Cup wins.
  Fact 0.1: Bart Cummings won the Melbourne Cup in 1965.
  Fact 0.2: Bart Cummings won the Melbourne Cup in 1966.
  Fact 0.3: Bart Cummings won the Melbourne Cup in 1967.
  Fact 0.4: Bart Cummings won the Melbourne Cup in 1974.
  Fact 0.5: Bart Cummings won the Melbourne Cup in 1975.
  Fact 0.6: Bart Cummings won the Melbourne Cup in 1977.
  Fact 0.7: Bart Cummings won the Melbourne Cup in 1979.
  Fact 0.8: Bart Cummings won the Melbourne Cup in 1990.
  Fact 0.9: Bart Cummings won the Melbourne Cup in 1991.
  Fact 0.10: Bart Cummings won the Melbourne Cup in 1996.
  Fact 0.11: Bart Cummings won the Melbourne Cup in 1999.
  Fact 0.12: Bart Cummings won the Melbourne Cup in 2008.
Sentence 1: 12 -- Bart Cummings ( 1965 , 1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 ) 5 -- Etienne de Mestre ( 1861 , 1862 , 1867 , 1877 , 1878 ) 5 -- Lee Freedman ( 1989 , 1992 , 1995 , 2004 , 2005 )
  Fact 1.0: Bart Cummings has 12 Melbourne Cup wins.
  Fact 1.1: Bart Cummings won the Melbourne Cup in 1965.
  Fact 1.2: Bart Cummings won the Melbourne Cup in 1966.
  Fact 1.3: Bart Cummings won the Melbourne Cup in 1967.
  Fact 1.4: Bart Cummings won the Melbourne Cup in 1974.
  Fact 1.5: Bart Cummings won the Melbourne Cup in 1975.
  Fact 1.6: Bart Cummings won the Melbourne Cup in 1977.
  Fact 1.7: Bart Cummings won the Melbourne Cup in 1979.
  Fact 1.8: Bart Cummings won the Melbourne Cup in 1990.
  Fact 1.9: Bart Cummings won the Melbourne Cup in 1991.
  Fact 1.10: Bart Cummings won the Melbourne Cup in 1996.
  Fact 1.11: Bart Cummings won the Melbourne Cup in 1999.
  Fact 1.12: Bart Cummings won the Melbourne Cup in 2008.
  Fact 1.13: Etienne de Mestre has 5 Melbourne Cup wins.
  Fact 1.14: Etienne de Mestre won the Melbourne Cup in 1861.
  Fact 1.15: Etienne de Mestre won the Melbourne Cup in 1862.
  Fact 1.16: Etienne de Mestre won the Melbourne Cup in 1867.
  Fact 1.17: Etienne de Mestre won the Melbourne Cup in 1877.
  Fact 1.18: Etienne de Mestre won the Melbourne Cup in 1878.
  Fact 1.19: Lee Freedman has 5 Melbourne Cup wins.
  Fact 1.20: Lee Freedman won the Melbourne Cup in 1989.
  Fact 1.21: Lee Freedman won the Melbourne Cup in 1992.
  Fact 1.22: Lee Freedman won the Melbourne Cup in 1995.
  Fact 1.23: Lee Freedman won the Melbourne Cup in 2004.
  Fact 1.24: Lee Freedman won the Melbourne Cup in 2005.
Sentence 2: 1877 is also the year that the trainer Etienne de Mestre won his fourth Melbourne Cup with Chester owned by Hon . James White . In 1878 , as in previous years De Mestre fielded more than one horse . He entered the favourite Firebell ( owned by W.S. Cox ) who finished last , Chester ( owned by Hon . James White ) the previous year 's winner who fell , and Calamia ( owned by de Mestre ) who , though less fancied , won easily by two lengths . First prize was £ 1,790 , the crowd was 80,000 and there were 30 starters . De Mestre 's 1878 win with Calamia brought to 5 the number of Melbourne Cups he had won . This record was not to be matched for nearly 100 years when the trainer Bart Cummings won his fifth Melbourne Cup in 1975 . Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 .
  Fact 2.0: In 1877, the trainer Etienne de Mestre won his fourth Melbourne Cup.
  Fact 2.1: In 1877, Etienne de Mestre won with Chester.
  Fact 2.2: Chester was owned by Hon. James White.
  Fact 2.3: In 1878, as in previous years, Etienne de Mestre fielded more than one horse.
  Fact 2.4: Etienne de Mestre entered the favourite Firebell in 1878.
  Fact 2.5: Firebell was owned by W.S. Cox.
  Fact 2.6: Firebell finished last in 1878.
  Fact 2.7: Etienne de Mestre entered Chester in 1878.
  Fact 2.8: Chester was owned by Hon. James White.
  Fact 2.9: Chester was the previous year's winner.
  Fact 2.10: Chester fell in 1878.
  Fact 2.11: Etienne de Mestre entered Calamia in 1878.
  Fact 2.12: Calamia was owned by Etienne de Mestre.
  Fact 2.13: Calamia was less fancied.
  Fact 2.14: Calamia won easily by two lengths in 1878.
  Fact 2.15: First prize in 1878 was £1,790.
  Fact 2.16: The crowd in 1878 was 80,000.
  Fact 2.17: There were 30 starters in 1878.
  Fact 2.18: De Mestre's 1878 win with Calamia brought to 5 the number of Melbourne Cups he had won.
  Fact 2.19: De Mestre's record of 5 Melbourne Cups was not matched for nearly 100 years.
  Fact 2.20: Bart Cummings won his fifth Melbourne Cup in 1975.
  Fact 2.21: Bart Cummings is regarded as the best Australian horse trainer of all time.
  Fact 2.22: Bart Cummings went on to win 12 Melbourne Cups, up to 2008.

Retrieved items:
<item 1>
Melbourne Cup
He only managed to finish 8th behind White Nose . 1941 - Skipton would be the last 3yo to win the race until 2017 . At the time 3yo 's had won more Melbourne
Cups than any other age group , but changes to qualifying conditions resulted in less 3 yo 's contesting the race . 1942 -- 44 -- The Melbourne Cup was run on
Saturdays during the war years . 1948 -- The photo finish camera was first used in Melbourne Cup . Rimfire beat Dark Marne . However , many on - course punters
believe the result should have been reversed , and it was later found that the camera was incorrectly aligned . 1958 -- The first Cup start from starting stalls
. 1960 -- For the first time the race was televised live to Sydney . 1962 -- `` Fashions on the Field '' was first held at the Carnival . 1972 - The Melbourne
Cup distance was updated to the metric 3,200 metres from the previous imperial distance of 2 miles which meant the race effectively became 18.6 metres shorter .
</item 1>

<item 2>
Melbourne Cup
Perhaps they should have kept their money , however . The outsider Briseis comfortably won by 1 length in the biggest field of all time , and in an extremely
good time , so it is unlikely that the horses who perished could have beaten her . 1877 is also the year that the trainer Etienne de Mestre won his fourth
Melbourne Cup with Chester owned by Hon . James White . In 1878 , as in previous years De Mestre fielded more than one horse . He entered the favourite Firebell
( owned by W.S. Cox ) who finished last , Chester ( owned by Hon . James White ) the previous year 's winner who fell , and Calamia ( owned by de Mestre ) who ,
though less fancied , won easily by two lengths . First prize was £ 1,790 , the crowd was 80,000 and there were 30 starters . De Mestre 's 1878 win with Calamia
brought to 5 the number of Melbourne Cups he had won . This record was not to be matched for nearly 100 years when the trainer Bart Cummings won his fifth
Melbourne Cup in 1975 .
</item 2>

<item 3>
Melbourne Cup
Most runners -- 39 ( 1890 ) Fewest runners -- 7 ( 1863 ) Most attempts -- Shadow King made six attempts to win the cup in seven years between 1929 and 1935 . He
ran 6th , 3rd , 2nd , 3rd , 2nd and 4th . Attendance ( edit ) The horse show as well as fashion show of Melbourne Cup takes place on the lawn The event is one
of the most popular spectator events in Australia , with sometimes over 110,000 people , some dressed in traditional formal raceday wear and others in all
manner of exotic and amusing costumes , attending the race . The record crowd was 122,736 in 2003 . The 1926 running of the Cup was the first time the 100,000
mark had been passed . Today the record at Flemington is held by the 2006 Victoria Derby when almost 130,000 attended . In 2007 , a limit was placed on the
Spring Carnival attendance at Flemington Racecourse and race - goers are now required to pre-purchase tickets .
</item 3>

<item 4>
Melbourne Cup
Both horses had been stabled in Japan . Corowa , NSW trained `` Leica Falcon '' also was not be permitted to race in Victoria , despite Corowa being close to
the Victorian border . Leica Falcon was ordained as the new staying star of Australian racing in 2005 when he ran fourth in both the Caulfield Cup and in Makybe
Diva 's famous third Melbourne Cup victory . But serious leg injuries saw the horse not race for another 20 months . Efficient , the previous year 's VRC Derby
winner , won the race . In 2013 , Damien Oliver returned from an eight - month ban , after betting against his own mount at a previous race meet , to win his
3rd Melbourne cup . 180 degree panorama of the racecourse Timeline of Notable events ( edit ) 1861 - The very first Melbourne Cup was held with 17 runners . The
eventful race ( a horse bolted prior to the start and 3 horses fell during the race of which 2 had to be put down ) was won by Archer . 1862 - Archer became the
first horse to win the race twice .
</item 4>

<item 5>
Melbourne Cup
1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 ) 5 -- Etienne de Mestre ( 1861 , 1862 , 1867 , 1877 , 1878 ) 5 -- Lee Freedman (
1989 , 1992 , 1995 , 2004 , 2005 ) Most wins by an owner ( edit ) 6 -- Lloyd Williams ( 1981 , 1985 , 2007 , 2012 , 2016 , 2017 ) 4 -- John Tait ( 1866 , 1868 ,
1871 , 1872 ) 4 -- Etienne de Mestre ( 1861 * , 1862 * , 1867 * , 1878 ) * The winners of these years were leased . 4 -- Dato Tan Chin Nam ( 1974 , 1975 , 1996
, 2008 ) Other records ( edit ) Record winning time -- 3.16.
</item 5>

<item 6>
Melbourne Cup
Volcanic Productions . p. 389 . ISBN 0 - 646 - 44865 - X . Jump up ^ Cavanough , Maurice , `` The Melbourne Cup '' , Jack Pollard P / L , North Sydney , 1976
Jump up ^ `` The Most Famous Racehorses in History '' . Retrieved 4 February 2011 . ^ Jump up to : Flemington Archived 14 July 2011 at the Wayback Machine .
Jump up ^ The Masters Touch , Racing with Etienne de Mestre , Winner of 5 Melbourne Cups by Keith W. Paterson , Published by Keith W. Paterson ( Nowra ) ( 2008
) ( ISBN 9780646500287 ) , Page 46 Jump up ^ Race May 13th 2008 09 : 34 ( 2008 - 05 - 13 ) . `` Aboriginal jockeys who won Melbourne Cup '' . Racingwrite.com .
Retrieved 2014 - 02 - 01 . Jump up ^ `` The wonder filly and a boy who carved their names into history '' . The Sydney Morning Herald . 1 November 2004 .
</item 6>

<item 7>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 7>

<item 8>
Melbourne Cup
The race was won by the George Hanlon trained 40 - 1 outsider Piping Lane ridden by John Letts and carrying only 48 kg . 1985 -- The first sponsored Melbourne
Cup , and the first million dollar Cup , with $650,000 for the winner . 1987 -- First female jockey to ride in the cup was Maree Lyndon on Argonaut Style .
Dunaden : 2011 Melbourne Cup winner , painted by Charles Church 1993 -- The Dermot Weld trained Irish gelding Vintage Crop became the first Northern hemisphere
trained horse to win the Melbourne Cup and the first Irish horse . 2001 -- Sheila Laxon , was the first woman trainer to officially win the Melbourne Cup .
However , Mrs. A. McDonald ( 1938 ) with Catalogue was really the first woman trainer to win . Women then could not be registered as trainers in Australia , and
it was her husband who was the registered trainer . Mrs. McDonald 's win was as a female trainer of a female owned horse . 2003 -- First Australian female
jockey to ride in the cup was Clare Lindop on Debben .
</item 8>

<item 9>
Melbourne Cup
Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 . Martini - Henry , the 1883 Melbourne Cup
winner In 1883 , the hardy New Zealand bred , Martini - Henry won the VRC Derby , the Melbourne Cup and on the following Monday retained his undefeated record
by winning Mares ' Produce Stakes . Phar Lap winning the Melbourne Cup Race from Second Wind and Shadow King on 5 November 1930 . Phar Lap , the most famous
horse in the world of his day , won the 1930 Melbourne Cup at 11 / 8 odds on , the shortest priced favourite in the history of the race . He had to be hidden
away at Geelong before the race after an attempt was made to shoot him and only emerged an hour before the race time of the Cup . Phar Lap also competed in 1929
and 1931 , but came 3rd and 8th respectively , despite heavy favouritism in both years . There are a few legends of the first Aboriginal jockey to ride a
Melbourne Cup .
</item 9>

<item 10>
Melbourne Cup
30 Kingston Rule ( 1990 ) Widest winning margin -- 8 lengths by Archer in 1862 and Rain Lover in 1968 . Heaviest weight carried by winner -- Carbine in 1890
with 10 stone 5 pounds ( 66 kg ) Makybe Diva holds the record for a mare with 58 kg in 2005 . The horse to carry the heaviest weight of all time was Phar Lap (
10 stone 10 pounds , or 68 kg ) in 1931 when he ran 8th . Longest odds winners -- Four horses have won at 100 -- 1 : The Pearl ( 1871 ) , Wotan ( 1936 ) , Old
Rowley ( 1940 ) , and Prince of Penzance ( 2015 ) . Shortest odds winner -- Phar Lap at 8 / 11 in 1930 . Favourites record -- 34 of 150 favourites ( 23 % ) have
won the Melbourne Cup .
</item 10>

<item 11>
Melbourne Cup
Subsequent foreign bred horses to win Cup were Backwood 1924 ; Phar Lap 1930 ; Wotan 1936 Belldale Ball 1980 ; At Talaq 1986 ; Kingston Rule 1990 ; Vintage Crop
1993 ; Jeune 1994 ; Media Puzzle 2002 ; Makybe Diva 2003 , 2004 , 2005 ; Americain 2010 and Dunaden 2011 . The 1938 Melbourne Cup was won by trainer Mrs. Allan
McDonald , who conditioned Catalogue . Mrs McDonald was a successful trainer in New Zealand , however , at the time women were not allowed to compete as
trainers in Australia so her husband 's name was officially recorded as the winning trainer . The 2001 edition was won by New Zealand mare Ethereal , trained by
Sheila Laxon , the first woman to formally train a Melbourne Cup winner . She also won the Caulfield Cup , a 2,400 metre race also held in Melbourne , and
therefore has won the `` Cups Double '' .
</item 11>

<item 12>
Melbourne Cup
The first jockey of Indigenous heritage to ride a Melbourne Cup winner was Frank Reys in 1973 on Gala Supreme , who had a Filipino father and a half -
Aboriginal mother . Recent years ( edit ) Wikinews has related news : Delta Blues wins 2006 Melbourne Cup Makybe Diva wins the Melbourne Cup Efficient wins
Melbourne Cup Viewed wins the 2008 Melbourne Cup The race has undergone several alterations in recent years , the most visible being the entry of many foreign -
trained horses . Most have failed to cope with the conditions ; the three successful `` foreign raids '' include two by Irish trainer Dermot K. Weld successful
in 1993 and 2002 , and one in 2006 by Katsumi Yoshida of Japan 's renowned Yoshida racing and breeding family . The attraction for foreigners to compete was ,
primarily , the low - profile change to the new `` quality handicap '' weighting system . The 1910 Melbourne Cup was won by Comedy King , the first foreign bred
horse to do so .
</item 12>

<item 13>
Melbourne Cup
2014 - Two horses die due to racing in the 2014 Melbourne Cup . Cup favourite Admire Rakti , who was carrying the heaviest weight since Think Big ( 1975 ) ,
died of heart failure in his stall after the race , and Araldo broke his leg and had to be euthanised after being spooked by a flag in the crowd after the race
. 2015 - First woman jockey to win the cup was Michelle Payne on Prince of Penzance who became only the 4th horse to win at odds of 100 - 1 . Red Cadeaux , the
only horse to finish 2nd in the race on 3 occasions , and a public favourite , did not finish due to a fetlock injury and unfortunately had to be euthanised 2
weeks later . 2016 - Lloyd Williams ( businessman ) becomes the first owner to have 5 Melbourne Cup winners and Jockey Kerrin McEvoy the Jockey with the
greatest timespan between his first and second Melbourne Cup winners ( 16 years between 2000 and 2016 ) as Almandin wins the cup narrowly over Heartbreak City .
</item 13>

<item 14>
Melbourne Cup
Maree Lyndon became the first female to ride in the Melbourne Cup , when she partnered Argonaut Style in 1987 , in which she ran second last in the 21 horse
field . In 2004 , Makybe Diva became the first mare to win two cups , and also the first horse to win with different trainers , after David Hall moved to Hong
Kong and transferred her to the Lee Freedman stables . The 2005 Melbourne Cup was held before a crowd of 106,479 . Makybe Diva made history by becoming the only
horse to win the race three times . Trainer Lee Freedman said after the race , `` Go and find the youngest child on the course , because that 's the only person
here who will have a chance of seeing this happen again in their lifetime . '' Due to the 2007 Australian Equine influenza outbreak , believed to have been
started by a horse brought into Australia from Japan , neither Delta Blues nor Pop Rock participated in the 2007 Melbourne Cup . Both horses had been stabled in
Japan .
</item 14>

<item 15>
Melbourne Cup
Prizemoney is distributed to the connections of each horse in the ratio of 85 percent to the owner , 10 percent to the trainer and 5 percent to the jockey . The
1985 Melbourne Cup , won by `` What a Nuisance '' , was the first race run in Australia with prize money of $1 million . The Cup currently has a $500,000 bonus
for the owner of the winner if it has also won the group one Irish St. Leger run the previous September . Melbourne Cup Year Prize Money 2017 $6,200,000 2016
$6,200,000 2015 $6,200,000 2014 $6,200,000 2013 $6,200,000 2012 $6,200,000 2011 $6,175,000 $6,000,000 2009 $5,500,000 2008 $5,500,000 2007 $5,000,000 2006
$5,000,000 2005 $5,000,000 $4,600,000 Trophies ( edit ) The 1976 cup won by Van der Hum .
</item 15>

<item 16>
Melbourne Cup
1862 - Archer became the first horse to win the race twice . 1863 - The smallest ever Melbourne Cup field of only 7 runners contested the race after several
horses were scratched in sympathy with Etienne de Mestre 's champion Archer being ruled out of the race on a technicality . 1869 - The Victorian Racing Club
introduced the four - day Spring Racing Carnival format . 1870 - The race was postponed a week . 1875 -- The first time the race was held on the first Tuesday
in November . 1876 - The youngest jockey in the history of the race Peter St. Albans won on Briseis aged 13 ( officially ) , but actually 12 years 11 months 23
days . 1882 -- The first bookmakers were licensed at Flemington . 1888 -- The first Gold whip was presented to the winning Cup jockey ( Mick O'Brien ) . 1890 -
The largest ever Melbourne Cup field of 39 runners contested the race with the champion Carbine ( horse ) winning and setting a weight carrying record of 10 st
5 lb ( 66 kg ) , which is unlikely to ever be beaten .
</item 16>

<item 17>
Melbourne Cup
He carried 53 lb ( 24 kg ) more than second placed horse Highborn . 1894 -- Strand starts were introduced to Flemington . 1896 -- The Melbourne Cup was first
filmed . This race was won by Newhaven . 1915 -- First woman owner to win was Mrs E.A. Widdis with Patrobas . 1916 -- The race was postponed until the following
Saturday . 1925 -- The first radio broadcast of the Melbourne Cup was made by the Australian Broadcasting Company . 1930 - The legendary Phar Lap won his
Melbourne Cup ( after a 3rd placing the previous year ) , as the shortest priced favourite in history and the only favourite to win at ' odds on ' ( 8 / 11 ) .
1931 -- The first year the totalisator operated at the Melbourne Cup . The Totalisator Agency Board was introduced in 1961 . It was also the last of 3 Melbourne
Cups that Phar Lap contested , where the handicappers allotted him 10 st 10 lb ( 68 kg ) , the heaviest weight ever carried in the race . He only managed to
finish 8th behind White Nose .
</item 17>

<item 18>
Melbourne Cup
1 Melbourne Cup Tour 3 History 3.1 Early years 3.2 Recent years 3.3 Timeline of notable events 3.4 Public holiday 4 Results and records 4.1 Most wins by a horse
4.2 Most wins by a jockey 4.3 Most wins by a trainer 4.4 Most wins by an owner 4.5 Other records 5 Attendance 6 Off the track 7 See also 8 Notes 9 Further
reading 10 External links Qualifying and race conditions ( edit ) 1932 & 1934 winner Peter Pan ridden by jockey Darby Munro , won twice The race is a quality
handicap for horses 3 years old and over , run over a distance of 3,200 metres , on the first Tuesday in November at Flemington Racecourse . The minimum
handicap weight is 50 kg . There is no maximum weight , but the top allocated weight must not be less than 57 kg . The weight allocated to each horse is
declared by the VRC Handicapper in early September .
</item 18>

<item 19>
Melbourne Cup
However , in the past far larger numbers were allowed - the largest field ever raced was 39 runners in 1890 . Quarantine ( edit ) International horses ( New
Zealand not included ) that are entered for the Melbourne Cup must undergo quarantine in an approved premises in their own country for a minimum period of 14
days before travelling to Australia . The premises must meet the Australian Government Standards . The Werribee International Horse Centre at Werribee
racecourse is the Victorian quarantine station for international horses competing in the Melbourne Spring Racing Carnival . The facility has stabling for up to
24 horses in five separate stable complexes and is located 32 km from the Melbourne CBD . Prize money and trophies ( edit ) Prize money ( edit ) The total prize
money for the 2017 race is A $ 6,200,000 , plus trophies valued at $175,000 . The first 10 past the post receive prizemoney , with the winner being paid $3.6
million , second $900,000 , third $450,000 , fourth $250,000 , fifth $175,000 , with sixth through to tenth place earning $125,000 .
</item 19>

<item 20>
Melbourne Cup
Melbourne Cup - Wikipedia Melbourne Cup Jump to : navigation , search For the most recent occurrence of the race , see 2017 Melbourne Cup . Melbourne Cup Group
I race Engraving of the finish line at the 1881 Melbourne Cup Location Flemington Racecourse Melbourne , Victoria , Australia Inaugurated 1861 ( List of
Melbourne Cup winners ) Race type Thoroughbred -- Flat racing Sponsor Emirates Airline Website Flemington Racecourse Race information Distance 3,200 metres (
2.0 miles ) Surface Turf Track Left - handed Qualification Three - year - olds and up Weight Handicap Purse A $ 6,200,000 ( 2017 ) The Melbourne Cup is
Australia 's most prestigious annual Thoroughbred horse race . It is a 3,200 metre race for three - year - olds and over , conducted by the Victoria Racing Club
on the Flemington Racecourse in Melbourne , Victoria as part of the Melbourne Spring Racing Carnival . It is the richest `` two - mile '' handicap in the world
, and one of the richest turf races . The event starts at 3pm on the first Tuesday in November and is known locally as `` the race that stops a nation '' .
</item 20>
=== END ITEM id=dbcf53456bcf8ca2 ===

=== ITEM id=7894a96cc2ce280b ===
Gold sentences and facts:
Sentence 0: Captain : Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring the Mayflower and Captain Jones .
  Fact 0.0: Christopher Jones was the captain of the Mayflower.
  Fact 0.1: Christopher Jones was about age 50.
  Fact 0.2: Christopher Jones was from Harwich, a seaport in Essex, England.
  Fact 0.3: Harwich was also the port of Christopher Jones's ship, the Mayflower.
  Fact 0.4: Christopher Jones and the Mayflower were veterans of the European cargo business.
  Fact 0.5: Christopher Jones and the Mayflower often carried wine to England.
  Fact 0.6: Neither Christopher Jones nor the Mayflower had ever crossed the Atlantic.
  Fact 0.7: By June 1620, Christopher Jones and the Mayflower had been hired for the Pilgrims' voyage by their business agents in London.
  Fact 0.8: Thomas Weston of the Merchant Adventurers was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.9: Robert Cushman was one of the business agents in London who hired the Mayflower for the Pilgrims' voyage.
  Fact 0.10: There is a historical marker in London honoring the Mayflower.
  Fact 0.11: There is a historical marker in London honoring Captain Jones.
Sentence 1: Captain Jones became master of the Mayflower 11 years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London . In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones , the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant Adventurers , and he eventually traveled to the Plymouth Colony himself .
  Fact 1.0: Captain Jones became master of the Mayflower 11 years before the Pilgrims' voyage.
  Fact 1.1: Captain Jones sailed the Mayflower cross-Channel taking English woolens to France.
  Fact 1.2: Captain Jones sailed the Mayflower bringing French wine to London.
  Fact 1.3: Captain Jones also transported hats, hemp, Spanish salt, hops, and vinegar to Norway.
  Fact 1.4: Captain Jones may have taken the Mayflower whaling in the North Atlantic in the Greenland area.
  Fact 1.5: The Mayflower had traveled to Mediterranean ports.
  Fact 1.6: The Mayflower was owned by Christopher Nichols, Robert Child, Thomas Short, and Christopher Jones.
  Fact 1.7: Christopher Jones was the ship's master.
  Fact 1.8: In 1620, Christopher Jones still owned a quarter share in the Mayflower.
  Fact 1.9: In 1620, Robert Child still owned a quarter share in the Mayflower.
  Fact 1.10: Thomas Weston chartered the Mayflower from Jones and Child in the summer of 1620 to undertake the Pilgrim voyage.
  Fact 1.11: Weston had a significant role in the Mayflower voyage due to his membership in the Company of Merchant Adventurers.
  Fact 1.12: Thomas Weston eventually traveled to the Plymouth Colony himself.
Sentence 2: Aft on the main deck in the stern was the cabin for Master Christopher Jones , measuring about ten by seven feet ( 3 m × 2.1 m ) . Forward of that was the steerage room , which housed a whipstaff ( tiller extension ) for sailing control ; not a wheel , as in later ships . Also here was the ship 's compass and probably also berths for the ship 's officers . Forward of the steerage room was the capstan , a vertical axle used to pull in ropes or cables . Far forward on the main deck , just aft of the bow , was the forecastle space where the ship 's cook prepared meals for the crew ; it may also have been where the ship 's sailors slept .
  Fact 2.0: The cabin for Master Christopher Jones was aft on the main deck in the stern.
  Fact 2.1: The cabin for Master Christopher Jones measured about ten by seven feet (3 m × 2.1 m).
  Fact 2.2: The steerage room was forward of the cabin.
  Fact 2.3: The steerage room housed a whipstaff (tiller extension) for sailing control.
  Fact 2.4: The whipstaff was not a wheel, unlike in later ships.
  Fact 2.5: The ship's compass was also in the same area as the steerage room.
  Fact 2.6: The ship probably also had berths for the ship's officers in the steerage room area.
  Fact 2.7: The capstan was forward of the steerage room.
  Fact 2.8: The capstan was a vertical axle used to pull in ropes or cables.
  Fact 2.9: The forecastle space was far forward on the main deck, just aft of the bow.
  Fact 2.10: The ship's cook prepared meals for the crew in the forecastle space.
  Fact 2.11: The ship's sailors may also have slept in the forecastle space.

Retrieved items:
<item 1>
Mayflower
In 1624 , Thomas Russell supposedly added to part of a farmhouse already there with timbers from a ship , believed to be from the Pilgrim ship Mayflower ,
bought from a shipbreaker 's yard in Rotherhithe . The well - preserved structure was a tourist attraction , receiving visitors each year from all over the
world and particularly from America , but it is now privately owned and not open to the public . Second Mayflower Another ship called the Mayflower made a
voyage from London to Plymouth Colony in 1629 carrying 35 passengers , many from the Pilgrim congregation in Leiden that organized the first voyage . This was
not the same ship that made the original voyage with the first settlers . This voyage began in May and reached Plymouth in August . This ship also made the
crossing from England to America in 1630 ( as part of the Winthrop Fleet ) , 1633 , 1634 , and 1639 . It attempted the trip again in 1641 , departing London in
October of that year under master John Cole , with 140 passengers bound for Virginia . It never arrived . On October 18 , 1642 , a deposition was made in
England regarding the loss .
</item 1>

<item 2>
Mayflower
In addition , he had also transported hats , hemp , Spanish salt , hops , and vinegar to Norway , and may have taken the Mayflower whaling in the North Atlantic
in the Greenland area . She had traveled to Mediterranean ports , being then owned by Christopher Nichols , Robert Child , Thomas Short , and Christopher Jones
, the ship 's master . In 1620 , Jones and Robert Child still owned their quarter shares in the ship , and it was from them that Thomas Weston chartered her in
the summer of 1620 to undertake the Pilgrim voyage . Weston had a significant role in the Mayflower voyage , due to his membership in the Company of Merchant
Adventurers , and he eventually traveled to the Plymouth Colony himself . There were 26 vessels bearing the same name as the Pilgrim ship in the Port Books of
England in the reign of James I ( 1603 -- 1625 ) , and the reason for this popularity of the name has never been found . One particular Mayflower that has
caused historical confusion is a Mayflower erroneously identified as one of the 1620 Pilgrims .
</item 2>

<item 3>
About 65 passengers boarded the Mayflower in London in July 1620, joining English Separatists arriving from Holland aboard the Speedwell. Repeated leaks forced
the Speedwell to turn back. The Mayflower reached Cape Cod on November 9, after which winter seas prevented the settlers from reaching Virginia. They anchored
at Provincetown Harbor on November 11 and signed the Mayflower Compact to establish order. An exploration party sought a settlement site. The ship wintered at
New Plymouth and
</item 3>

<item 4>
Mayflower crew estimates range from at least 17 to about 30 sailors; their names are largely unknown. Captain Christopher Jones, about 50 and from Harwich,
commanded the vessel, a veteran of European cargo voyages but not an Atlantic crossing. Hired in 1620 for the Pilgrims’ voyage, Jones sailed with pilots John
Clark and Robert Coppin. Clark, an experienced mariner, had sailed to Jamestown, been imprisoned by Spain for seven years, and returned to
</item 4>

<item 5>
Mayflower
He then writes about how they decided to relocate to Plymouth after a difficult encounter with the Nausets at First Encounter Beach in December 1620 . However ,
the only contemporary account of events , William Bradford 's History of Plymouth Plantation , records only that the pilgrims took `` some '' of the corn , to
show to others back at the boat , leaving the rest . They later took what they needed from another store of grain , but paid the natives back in six months ,
and there was no resulting conflict . Also there was found more of their corn and of their beans of various colors ; the corn and beans they brought away ,
purposing to give them full satisfaction when they should meet with any of them as , about some six months afterward they did , to their good content . First
winter During the winter , the passengers remained on board the Mayflower , suffering an outbreak of a contagious disease described as a mixture of scurvy ,
pneumonia , and tuberculosis . When it ended , only 53 passengers remained -- just over half ; half of the crew died , as well .
</item 5>

<item 6>
Mayflower
The Mayflower lay in New Plymouth harbor through the winter of 1620 -- 21 , then set sail for England on April 5 , 1621 , her empty hold ballasted with stones
from the Plymouth Harbor shore . As with the Pilgrims , her sailors had been decimated by disease . Jones had lost his boatswain , his gunner , three
quartermasters , the cook , and more than a dozen sailors . The Mayflower made excellent time on her voyage back to England . The westerly winds that had
buffeted her coming out pushed her along going home , and she arrived at the home port of Rotherhithe in London on May 6 , 1621 , less than half the time that
it had taken her to sail to America . '' Jones died after coming back from a voyage to France on March 5 , 1622 , at about age 52 . For the next two years , the
Mayflower lay at her berth in Rotherhithe , not far from Jones ' grave at St. Mary 's church .
</item 6>

<item 7>
Mayflower
Mary 's church . By 1624 , she was no longer useful as a ship ; her subsequent fate is unknown , but she was probably broken up about that time . Passengers For
more details on the passenger list , see List of passengers on the Mayflower . Some families traveled together , while some men came alone , leaving families in
England and Leiden . Two wives on board were pregnant ; Elizabeth Hopkins gave birth to son Oceanus while at sea , and Susanna White gave birth to son Peregrine
in late November while the ship was anchored in Cape Cod Harbor . He is historically recognized as the first European child born in the New England area . One
child died during the voyage , and there was one stillbirth during the construction of the colony . According to the Mayflower passenger list , just over a
third of the passengers were Puritan Separatists who sought to break away from the established Church of England and create a society along the lines of their
religious ideals . Others were hired hands , servants , or farmers recruited by London merchants , all originally destined for the Colony of Virginia .
</item 7>

<item 8>
Mayflower
There were 102 passengers , and the crew is estimated to have been about 30 , but the exact number is unknown . This voyage has become an iconic story in some
of the earliest annals of American history , with its story of death and of survival in the harsh New England winter environment . The culmination of the voyage
in the signing of the Mayflower Compact was an event which established a rudimentary form of democracy , with each member contributing to the welfare of the
community . There was a second ship named Mayflower that made the London to Plymouth , Massachusetts voyage several times . Contents ( hide ) 1 Mayflower
structure and layout 1.1 General layout 1.1. 1 Main deck 1.1. 2 Gun deck 1.1. 3 Gun deck armament 1.1.
</item 8>

<item 9>
Mayflower
Time was measured with the ancient method of an hourglass . Arrival in America On November 9 , 1620 , they sighted present - day Cape Cod . They spent several
days trying to sail south to their planned destination of the Colony of Virginia , where they had obtained permission to settle from the Company of Merchant
Adventurers . However , strong winter seas forced them to return to the harbor at Cape Cod hook , well north of the intended area , where they anchored on
November 11 . The settlers wrote and signed the Mayflower Compact after the ship dropped anchor at Cape Cod , in what is now Provincetown Harbor , in order to
establish legal order and to quell increasing strife within the ranks . On Monday , November 27 , an exploring expedition was launched under the direction of
Capt . Christopher Jones to search for a suitable settlement site . As master of the Mayflower , Jones was not required to assist in the search , but he
apparently thought it in his best interest to assist the search expedition . There were 34 persons in the open shallop : 24 passengers and 10 sailors .
</item 9>

<item 10>
The Mayflower was an English Dutch-style cargo fluyt, partly owned by Christopher Jones, that carried about 135 English Puritans—later known as the
Pilgrims—from Plymouth, England, to the New World in 1620. It was roughly 80–90 feet long on deck, with a tonnage of about 180 tons. The ship left service
between 1622 and 1624 and was most likely dismantled around 1624.
</item 10>

<item 11>
The Mayflower was a square-rigged, beak-bowed Pilgrim ship with high, castle-like structures at the bow and stern. These sheltered the crew and main deck from
the weather, reflecting the typical design of English merchant ships in the early 17th century. The source also outlines its armament, cargo hold, voyage,
passengers, crew, and later history.
</item 11>

<item 12>
Mayflower
He was named in Mourt 's Relation , London 1622 , under a date of January 12 , 1621 as a leader of an expedition to rescue Pilgrims lost in the forest for
several days while searching for housing - roof thatch . It is unknown in what capacity he came to the Mayflower and his given name is unknown . The title of ``
Master '' indicates that he was a person of some authority and prominence in the company . He may have been a principal officer of the Mayflower . No more is
known of him ; he may have returned to England on the Mayflower 's April 1621 voyage or died of the illnesses that affected so many that first winter . Later
history Three of Mayflower 's owners applied to the Admiralty court for an appraisal of the ship on May 4 , 1624 , two years after Captain Jones ' death in 1622
; one of these applicants was Jones ' widow Mrs. Josian ( Joan ) Jones . This appraisal probably was made to determine the valuation of the ship for the purpose
of settling the estate of its late master .
</item 12>

<item 13>
Mayflower
At his death , his estate consisted of extensive footwear and other items of clothing , and made his daughter Priscilla and her husband John Alden quite
prosperous . No cattle or beasts of draft or burden were brought on the journey , but there were pigs , goats , and poultry . Some passengers brought family
pets such as cats and birds . Peter Browne took his large bitch mastiff , and John Goodman brought along his spaniel . Mayflower officers , crew , and others
According to author Charles Banks , the officers and crew of the Mayflower consisted of a captain , four mates , four quartermasters , surgeon , carpenter ,
cooper , cooks , boatswains , gunners , and about 36 men before the mast , making a total of about 50 . The entire crew stayed with the Mayflower in Plymouth
through the winter of 1620 -- 1621 , and about half of them died during that time . The remaining crewmen returned to England on the Mayflower , which sailed
for London on April 5 , 1621 . Crew members per various sources Banks states that the crew totaled 36 men before the mast and 14 officers , making a total of 50
.
</item 13>

<item 14>
Mayflower
Nathaniel Philbrick estimates between 20 and 30 sailors in her crew whose names are unknown . Nick Bunker states that Mayflower had a crew of at least 17 and
possibly as many as 30 . Caleb Johnson states that the ship carried a crew of about 30 men , but the exact number is unknown . Officers and crew Captain :
Christopher Jones . About age 50 , of Harwich , a seaport in Essex , England , which was also the port of his ship Mayflower . He and his ship were veterans of
the European cargo business , often carrying wine to England , but neither had ever crossed the Atlantic . By June 1620 , he and the Mayflower had been hired
for the Pilgrims voyage by their business agents in London , Thomas Weston of the Merchant Adventurers and Robert Cushman . Historical marker in London honoring
the Mayflower and Captain Jones . Masters Mate : John Clark ( Clarke ) , Pilot . By age 45 in 1620 , Clark already had greater adventures than most other
mariners of that dangerous era . His piloting career began in England about 1609 .
</item 14>

<item 15>
The Mayflower carried 102 passengers; crew estimates range from about 30 to 50. Its voyage became an iconic story of hardship, survival, and death during the
New England winter. The Mayflower Compact established a basic form of self-government and shared responsibility. Passengers brought pigs, goats, poultry, and
pets, but no draft animals. The crew wintered in Plymouth; about half died, and survivors sailed for London on April 5, 1621. A second ship named May
</item 15>

<item 16>
Mayflower
It was now early September , and they had no choice but to abandon the Speedwell and make a determination on her passengers . This was a dire event , as the
ship had wasted vital funds and was considered very important to the future success of their settlement in America . Both ships returned to Plymouth , where
some of the Speedwell passengers joined the Mayflower and others returned to Holland . The Mayflower then continued on her voyage to America , and the Speedwell
was sold soon afterwards . Mayflower carried 102 passengers plus a crew of 25 to 30 officers and men , bringing the total to approximately 130 . According to
William Bradford , Speedwell was refitted and `` made many voyages ... to the great profit of her owners . '' Bradford later implied that the Speedwell 's
master used `` cunning and deceit '' to abort the voyage , possibly by causing leaks in the ship and motivated by a fear of starving to death in America .
Mayflower sets sail For more details on acquisition of the ship and the planning of the voyage , see Pilgrims ( Plymouth Colony ) . In early September , western
gales began to make the North Atlantic a dangerous place for sailing .
</item 16>

<item 17>
Mayflower
Or some of the records of the period may have been lost . Voyage Speedwell and Mayflower Mayflower arrived in the `` Cape Cod fishhook '' , 11 November 1620 (
satellite photo , 1997 ) Approximately 65 passengers embarked the Mayflower in the middle of July 1620 at its home port in the Rotherhithe district of London on
the Thames river . The ship then proceeded down the Thames into the English Channel and then on to the south coast of England to anchor at Southampton Water .
The Mayflower waited there for a rendezvous on July 22 with the Speedwell . Speedwell was coming from Holland with English separatist Puritans , members of the
Leiden congregation who had been living in Holland to escape religious persecution in England . The two ships set sail for America around August 5 , but the
Speedwell sprang a leak shortly after , and the two ships were brought into Dartmouth for repairs . They made a new start after the repairs , and they were more
than 200 miles ( 320 km ) beyond Land 's End at the southwestern tip of England when Speedwell sprang another leak .
</item 17>

<item 18>
Mayflower
Mayflower - wikipedia Mayflower Jump to : navigation , search For other ships , see Mayflower ( ship ) . For other uses , see Mayflower ( disambiguation ) .
Mayflower in Plymouth Harbor by William Halsall ( 1882 ) Name : Mayflower Owner : Christopher Jones ( 1⁄4 of the ship ) Maiden voyage : Before 1609 Out of
service : 1622 -- 1624 Fate : most likely taken apart by Rotherhithe shipbreaker c. 1624 . General characteristics Class and type : Dutch cargo fluyt Tonnage :
180 tons + Length : c. 80 -- 90 ft ( 24 -- 27.5 m ) on deck , 100 -- 110 ft ( 30 -- 33.5 m ) overall . Decks : Around 4 Capacity : Unknown , but carried c. 135
people during the historical voyage to what they would call Plymouth Colony The Mayflower was an English ship that famously transported the first English
Puritans , known today as the Pilgrims , from Plymouth , England to the New World in 1620 .
</item 18>

<item 19>
Mayflower
Other items included most of their clothing and bedding . The hold also stored the passengers ' personal weapons and military equipment -- armor , muskets ,
gunpowder , and shot , as well as swords and bandoliers . It also stored all the tools that the Pilgrims would need , as well as all the equipment and utensils
needed to prepare meals in the New World . It is also known that some Pilgrims loaded trade goods on board , including Isaac Allerton , William Mullins , and
possibly others ; these also most likely were stored in the cargo hold . Early history It is not known when and where the Mayflower was built , but it is likely
that she was launched at Harwich in the county of Essex , England . She was designated as `` of Harwich '' in the Port Books of 1609 -- 11 , although later
known as `` of London '' . Harwich was also the birthplace of Mayflower master Christopher Jones about 1570 . Captain Jones became master of the Mayflower 11
years prior to the Pilgrims ' voyage , sailing the ship cross-Channel taking English woolens to France and bringing French wine to London .
</item 19>

<item 20>
The Mayflower was an aging, armed English merchant ship, probably about 100 feet long and 180–200 tons, captained by Christopher Jones. In September 1620, after
delays and the Speedwell’s failure, it sailed with 102 passengers and roughly 25–30 crew. Crowded conditions, dwindling food, storms, and illness marked the
Atlantic crossing; the ship reached Cape Cod in November. Passengers signed the Mayflower Compact and settled at Plymouth, where about half
</item 20>
=== END ITEM id=7894a96cc2ce280b ===

=== ITEM id=4aa4150b14bcdfa6 ===
Gold sentences and facts:
Sentence 0: A regulatory site ( also known as an `` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes conformational changes which changes the enzyme 's activity .
  Fact 0.0: A regulatory site is also known as an allosteric site.
  Fact 0.1: A regulatory site is a site on an allosteric protein.
  Fact 0.2: A modulator molecule binds to a regulatory site on an allosteric protein.
  Fact 0.3: A modulator molecule is also known as an allosteric regulator.
  Fact 0.4: The ligand-binding site on a receptor or enzyme is distinct from the active site.
  Fact 0.5: Allosteric modulators alter enzyme activity by binding to the regulatory site.
  Fact 0.6: Some allosteric regulators activate enzymes.
  Fact 0.7: Other allosteric regulators inhibit enzymes.
  Fact 0.8: The working hypothesis is that when allosteric regulators bind to the regulatory site, the protein undergoes conformational changes.
  Fact 0.9: The working hypothesis is that these conformational changes change the enzyme's activity.

Retrieved items:
<item 1>
ATP synthase
10180 . PMC 4718723 . PMID 26439008 . Jump up ^ Goodsell D ( December 2005 ) . `` ATP Synthase '' . Molecule of the Month . RCSB PDB . doi : 10.2210 / rcsb_pdb
/ mom_2005_12 . ^ Jump up to : Velours J , Paumard P , Soubannier V , Spannagel C , Vaillier J , Arselin G , Graves PV ( May 2000 ) . `` Organisation of the
yeast ATP synthase F ( 0 ) : a study based on cysteine mutants , thiol modification and cross-linking reagents '' . Biochimica et Biophysica Acta. 1458 ( 2 -- 3
) : 443 -- 56 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00093 - 1 . PMID 10838057 . Jump up ^ Fernandez Moran H , Oda T , Blair PV , Green DE ( July 1964 ) .
</item 1>

<item 2>
Regulatory site
This biochemistry article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Regulatory_site&oldid=807494796 '' Categories : Protein structure Biochemistry stubs Hidden categories : Articles to
be merged from October 2017 All articles to be merged Articles lacking sources from December 2009 All articles lacking sources All stub articles Talk About
Wikipedia Add links This page was last edited on 28 October 2017 , at 09 : 38 . About Wikipedia
</item 2>

<item 3>
ATP synthase
According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations
supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase .
A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central
stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go
through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk
rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low -
resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex .
</item 3>

<item 4>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 4>

<item 5>
ATP synthase
Nature Structural Biology . 7 ( 11 ) : 1055 -- 61 . doi : 10.1038 / 80981 . PMID 11062563 . Jump up ^ Menz RI , Walker JE , Leslie AG ( August 2001 ) . ``
Structure of bovine mitochondrial F ( 1 ) - ATPase with nucleotide bound to all three catalytic sites : implications for the mechanism of rotary catalysis '' .
Cell. 106 ( 3 ) : 331 -- 41 . PMID 11509182 . Further reading ( edit ) Nick Lane : The Vital Question - Energy , Evolution , and the Origins of Complex Life ,
Ww Norton , 2015 - 07 - 20 , ISBN 978 - 0393088816 ( Link points to Figure 10 showing model of ATP synthase ) External links ( edit ) Boris A. Feniouk : `` ATP
synthase -- a splendid molecular machine '' Well illustrated ATP synthase lecture by Antony Crofts of the University of Illinois at Urbana - Champaign .
</item 5>

<item 6>
ATP synthase
Simplified model of F F - ATPase alias ATP synthase of E. coli . Subunits of the enzyme are labeled accordingly . Rotation engine of ATP synthase . Located
within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c -
ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that
can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane . F region ( edit ) The
F portion of ATP synthase is hydrophilic and responsible for hydrolyzing ATP . Subunits α ( \ displaystyle \ alpha ) and β ( \ displaystyle \ beta ) make a
hexamer with 6 binding sites . Three of them are catalytically inactive and they bind ADP . Other three subunits catalyze the ATP synthesis .
</item 6>

<item 7>
ATP synthase
Jump up ^ Ahmad Z , Okafor F , Laughlin TF . `` Role of Charged Residues in the Catalytic Sites of Escherichia coli ATP Synthase '' . Journal of Amino Acids.
2011 : 785741 . doi : 10.4061 / 2011 / 785741 . PMID 22312470 . Jump up ^ Devenish RJ , Prescott M , Roucou X , Nagley P ( May 2000 ) . `` Insights into ATP
synthase assembly and function through the molecular genetic manipulation of subunits of the yeast mitochondrial enzyme complex '' . Biochimica et Biophysica
Acta. 1458 ( 2 -- 3 ) : 428 -- 42 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00092 - X . PMID 10838056 . Jump up ^ Kabaleeswaran V , Puri N , Walker JE , Leslie AG ,
Mueller DM ( November 2006 ) . `` Novel features of the rotary catalytic mechanism revealed in the structure of yeast F ATPase '' .
</item 7>

<item 8>
Regulatory site
Regulatory site - Wikipedia Regulatory site Jump to : navigation , search It has been suggested that this article be merged with Allosteric regulation . (
Discuss ) Proposed since October 2017 . This article does not cite any sources . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to remove this template message ) A regulatory site ( also known as an
`` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a
receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators
activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes
conformational changes which changes the enzyme 's activity . This biochemistry article is a stub . You can help Wikipedia by expanding it .
</item 8>

<item 9>
ATP synthase
Because of its rotating subunit ATP Synthase is a molecular machine . Contents ( hide ) 1 Nomenclature 2 Structure and function 2.1 F region 2.2 F region 3
Binding model 4 Physiological role 5 Evolution 6 In different species 6.1 E. coli 6.2 Yeast 6.3 Plant 6.4 Bovine 6.5 Human 7 See also 8 References 9 Further
reading 10 External links Nomenclature ( edit ) The F fraction derives its name from the term `` Fraction 1 '' and F ( written as a subscript letter `` o '' ,
not `` zero '' ) derives its name from being the binding fraction for oligomycin , a type of naturally - derived antibiotic that is able to inhibit the F unit
of ATP synthase . These functional regions consist of different protein subunits -- refer to tables . Structure and function ( edit ) Bovine mitochondrial ATP
synthase . The F , F , axle , and stator regions are color coded magenta , green , orange , and cyan respectively . Simplified model of F F - ATPase alias ATP
synthase of E. coli .
</item 9>

<item 10>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 10>

<item 11>
ATP synthase
`` Atomic model for the dimeric FO region of mitochondrial ATP synthase '' . Science . 358 ( 6365 ) : 936 -- 40 . doi : 10.1126 / science. aao4815 . PMID
29074581 . Jump up ^ Gresser MJ , Myers JA , Boyer PD ( October 1982 ) . `` Catalytic site cooperativity of beef heart mitochondrial F adenosine triphosphatase
. Correlations of initial velocity , bound intermediate , and oxygen exchange measurements with an alternating three - site model '' . The Journal of Biological
Chemistry . 257 ( 20 ) : 12030 -- 8 . PMID 6214554 . Jump up ^ Nakamoto RK , Baylis Scanlon JA , Al - Shawi MK ( August 2008 ) . `` The rotary mechanism of the
ATP synthase '' . Archives of Biochemistry and Biophysics. 476 ( 1 ) : 43 -- 50 . doi : 10.1016 / j. abb. 2008.05. 004 . PMC 2581510 .
</item 11>

<item 12>
ATP synthase
`` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 . Properties of a factor conferring oligomycin sensitivity on mitochondrial
adenosine triphosphatase '' . The Journal of Biological Chemistry . 241 ( 10 ) : 2461 -- 6 . PMID 4223640 . Jump up ^ Mccarty RE ( November 1992 ) . `` A plant
biochemist 's view of H + - ATPases and ATP synthases `` . The Journal of Experimental Biology . 172 ( Pt 1 ) : 431 -- 441 . PMID 9874753 . Jump up ^ PDB : 5ARA
​ ; Zhou A , Rohou A , Schep DG , Bason JV , Montgomery MG , Walker JE , Grigorieff N , Rubinstein JL ( October 2015 ) . `` Structure and conformational states
of the bovine mitochondrial ATP synthase by cryo - EM '' . eLife. 4 : e10180 . doi : 10.7554 / eLife. 10180 . PMC 4718723 . PMID 26439008 .
</item 12>

<item 13>
ATP synthase
Chloroplast Electron transfer chain Flavoprotein Mitochondrion Oxidative phosphorylation P - ATPase Proton pump Rotating locomotion in living systems
Transmembrane ATPase V - ATPase References ( edit ) Jump up ^ Okuno D , Iino R , Noji H ( April 2011 ) . `` Rotation and structure of FOF1 - ATP synthase '' .
Journal of Biochemistry . 149 ( 6 ) : 655 -- 64 . doi : 10.1093 / jb / mvr049 . PMID 21524994 . Jump up ^ Junge W , Nelson N ( June 2015 ) . `` ATP synthase ''
. Annual Review of Biochemistry . 84 : 631 -- 57 . doi : 10.1146 / annurev - biochem - 060614 - 034124 . PMID 25839341 . Jump up ^ Kagawa Y , Racker E ( May
1966 ) . `` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 .
</item 13>

<item 14>
ATP synthase
5.5 - 6 : Polymerization motors Dynamin Tubulin Enzymes Activity Active site Binding site Catalytic triad Oxyanion hole Enzyme promiscuity Catalytically perfect
enzyme Coenzyme Cofactor Enzyme catalysis Regulation Allosteric regulation Cooperativity Enzyme inhibitor Classification EC number Enzyme superfamily Enzyme
family List of enzymes Kinetics Enzyme kinetics Eadie -- Hofstee diagram Hanes -- Woolf plot Lineweaver -- Burk plot Michaelis -- Menten kinetics Types EC1
Oxidoreductases ( list ) EC2 Transferases ( list ) EC3 Hydrolases ( list ) EC4 Lyases ( list ) EC5 Isomerases ( list ) EC6 Ligases ( list ) Molecular and
Cellular Biology portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=ATP_synthase&oldid=821081799 '' Categories : Enzymes Cellular respiration
Photosynthesis EC 3.6.
</item 14>

<item 15>
Protein biosynthesis
Serine -- Tyrosine -- Glycine p - Hydroxybenzylidene - imidazolinone formation Histidine -- Tyrosine -- Glycine 4 - ( p - hydroxybenzylidene ) - 5 -
imidazolinone formation Crosslinks between four AAs Allysine - Allysine - Allysine - Lysine Desmosine Gene expression Introduction to genetics Genetic code
Central dogma DNA → RNA → Protein Special transfers RNA → RNA RNA → DNA Protein → Protein Transcription Types Bacterial Eukaryotic Key elements Transcription
factor RNA polymerase Promoter Post-transcription Precursor mRNA ( pre-mRNA / hnRNA ) 5 ' capping Splicing Polyadenylation Histone acetylation and deacetylation
Translation Types Prokaryotic Eukaryotic Key elements Ribosome Transfer RNA ( tRNA ) Ribosome - nascent chain complex ( RNC ) Post-translational modification (
functional groups peptides structural changes ) Regulation Epigenetic imprinting Transcriptional Gene regulatory network cis - regulatory element lac operon
Post-transcriptional sequestration ( P - bodies ) alternative splicing microRNA Translational Post-translational reversible irreversible
</item 15>

<item 16>
ATP synthase
Depiction of ATP synthase using the chemiosmotic proton gradient to power ATP synthesis through oxidative phosphorylation . In the 1960s through the 1970s ,
Paul Boyer , a UCLA Professor , developed the binding change , or flip - flop , mechanism theory , which postulated that ATP synthesis is dependent on a
conformational change in ATP synthase generated by rotation of the gamma subunit . The research group of John E. Walker , then at the MRC Laboratory of
Molecular Biology in Cambridge , crystallized the F catalytic - domain of ATP synthase . The structure , at the time the largest asymmetric protein structure
known , indicated that Boyer 's rotary - catalysis model was , in essence , correct . For elucidating this , Boyer and Walker shared half of the 1997 Nobel
Prize in Chemistry . The crystal structure of the F showed alternating alpha and beta subunits ( 3 of each ) , arranged like segments of an orange around a
rotating asymmetrical gamma subunit .
</item 16>

<item 17>
ATP synthase
Proton and Sodium translocating F - type , V - type and A-type ATPases in OPM database The Nobel Prize in Chemistry 1997 to Paul D. Boyer and John E. Walker for
the enzymatic mechanism of synthesis of ATP ; and to Jens C. Skou , for discovery of an ion - transporting enzyme , Na + , K + - ATPase . Harvard Multimedia
Production Site -- Videos -- ATP synthesis animation David Goodsell : `` ATP Synthase - Molecule of the Month '' Membrane transport protein : ion pumps ,
ATPases / ATP synthase ( TC 3A2 - 3A3 ) F - , V - , and A-type ATPase ( 3. A.
</item 17>

<item 18>
Protein biosynthesis
( P - bodies ) alternative splicing microRNA Translational Post-translational reversible irreversible Influential people François Jacob Jacques Monod Proteins
Processes Protein biosynthesis Post-translational modification Protein folding Protein targeting Proteome Protein methods Structures Protein structure Protein
structural domains Proteasome Types List of types of proteins List of proteins Membrane protein Globular protein Globulin Albumin Fibrous protein Proteins : key
methods of study Experimental Protein purification Green fluorescent protein Western blot Protein immunostaining Protein sequencing Gel electrophoresis /
Protein electrophoresis Protein immunoprecipitation Peptide mass fingerprinting / Protein mass spectrometry Dual - polarization interferometry Microscale
thermophoresis Chromatin immunoprecipitation Surface plasmon resonance Isothermal titration calorimetry X-ray crystallography Protein NMR Cryo - electron
microscopy Freeze - fracture electron microscopy Bioinformatics Protein structure prediction Protein -- protein docking Protein structural alignment Protein
ontology Protein -- protein interaction prediction Assay Enzyme assay Protein assay Secretion assay Display techniques Bacterial display mRNA display Phage
display Ribosome display Yeast display Super-resolution microscopy Photoactivated localization microscopy Vertico SMI Metabolism portal Retrieved from ``
https://en.wikipedia.org/w/index.
</item 18>

<item 19>
ATP synthase
This may have evolved to carry out the reverse reaction and act as an ATP synthase . In different species ( edit ) E coli ( edit ) E. coli ATP synthase is the
simplest known form of ATP synthase , with 8 different subunit types . Yeast ( edit ) Yeast ATP synthase is one of the best - studied eukaryotic ATP synthases ;
and five F , eight F subunits , and seven associated proteins have been identified . Most of these proteins have homologues in other eukaryotes . Plant ( edit )
In plants , ATP synthase is also present in chloroplasts ( CF F - ATP synthase ) . The enzyme is integrated into thylakoid membrane ; the CF - part sticks into
stroma , where dark reactions of photosynthesis ( also called the light - independent reactions or the Calvin cycle ) and ATP synthesis take place . The overall
structure and the catalytic mechanism of the chloroplast ATP synthase are almost the same as those of the mitochondrial enzyme . However , in chloroplasts , the
proton motive force is generated not by respiratory electron transport chain but by primary photosynthetic proteins .
</item 19>

<item 20>
ATP synthase
type 8 : ATP8A1 ATP8B1 ATP8B2 ATP8B3 ATP8B4 Class II , type 9 : ATP9A ATP9B Class V , type 10 : ATP10A ATP10B ATP10D Class VI , type 11 : ATP11A ATP11B ATP11C
type 13 : ATP13A1 ATP13A2 ATP13A3 ATP13A4 ATP13A5 see also ATPase disorders Mitochondrial proteins Outer membrane fatty acid degradation Carnitine
palmitoyltransferase I Long - chain - fatty - acid -- CoA ligase tryptophan metabolism Kynureninase monoamine neurotransmitter metabolism Monoamine oxidase
Intermembrane space Adenylate kinase Creatine kinase Inner membrane oxidative phosphorylation Coenzyme Q -- cytochrome c reductase Cytochrome c NADH
dehydrogenase Succinate dehydrogenase pyrimidine metabolism Dihydroorotate dehydrogenase mitochondrial shuttle Malate - aspartate shuttle Glycerol phosphate
shuttle other Glutamate aspartate transporter Glycerol - 3 - phosphate dehydrogenase ATP synthase Carnitine
</item 20>
=== END ITEM id=4aa4150b14bcdfa6 ===
