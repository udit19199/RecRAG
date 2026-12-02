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

=== ITEM id=08837fe5476b6b6b ===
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
Various businesses also closed at lunchtime . It took some years before the purpose of the declared holiday was acknowledged in the Victoria Government Gazette
. The Gazette of 31 October 1873 announced that the following Thursday ( Cup Day ) be observed as a bank and civil ( public ) service holiday . Horse Makybe
Diva won three Melbourne Cups Results and records ( edit ) Main articles : List of Melbourne Cup winners and List of Melbourne Cup placings Most wins by a horse
( edit ) 3 -- Makybe Diva ( 2003 , 2004 , 2005 ) 2 -- Think Big ( 1974 , 1975 ) 2 -- Rain Lover ( 1968 , 1969 ) 2 -- Peter Pan ( 1932 , 1934 ) 2 -- Archer (
1861 , 1862 ) Most wins by a jockey ( edit ) 4 -- Bobby Lewis ( 1902 , 1915 , 1919 , 1927 ) 4 -- Harry White ( 1974 , 1975 , 1978 , 1979 ) Most wins by a
trainer ( edit ) 12 -- Bart Cummings ( 1965 , 1966 ,
</item 1>

<item 2>
Melbourne Cup
In protest of this decision and in a show of solidarity , many of de Mestre 's owners boycotted the third race and scratched their horses in sympathy . As a
result , the Melbourne Cup of that year ran with only 7 starters , the smallest number in the history of the Cup . In 1865 , Adam Lindsay Gordon wrote a verse
in which the Melbourne Cup winner was called Tim Whiffler . Two years later in 1867 two horses with the name Tim Whiffler ran in the Melbourne Cup . ( The year
before in 1866 two horses with the same name , Falcon , also ran in the Melbourne Cup . ) To distinguish between the two Tim Whifflers they were called ``
Sydney '' Tim Whiffler and `` Melbourne '' Tim Whiffler . `` Sydney '' Tim Whiffler actually won the Cup . He was trained by Etienne de Mestre , and like Archer
before him raced in de Mestre 's name but was leased from the `` Exeter Farm '' . As early as 1865 , Cup day was a half - holiday in Melbourne for public
servants and bank officials . Various businesses also closed at lunchtime .
</item 2>

<item 3>
Melbourne Cup
Perhaps they should have kept their money , however . The outsider Briseis comfortably won by 1 length in the biggest field of all time , and in an extremely
good time , so it is unlikely that the horses who perished could have beaten her . 1877 is also the year that the trainer Etienne de Mestre won his fourth
Melbourne Cup with Chester owned by Hon . James White . In 1878 , as in previous years De Mestre fielded more than one horse . He entered the favourite Firebell
( owned by W.S. Cox ) who finished last , Chester ( owned by Hon . James White ) the previous year 's winner who fell , and Calamia ( owned by de Mestre ) who ,
though less fancied , won easily by two lengths . First prize was £ 1,790 , the crowd was 80,000 and there were 30 starters . De Mestre 's 1878 win with Calamia
brought to 5 the number of Melbourne Cups he had won . This record was not to be matched for nearly 100 years when the trainer Bart Cummings won his fifth
Melbourne Cup in 1975 .
</item 3>

<item 4>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 4>

<item 5>
Melbourne Cup
Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 . Martini - Henry , the 1883 Melbourne Cup
winner In 1883 , the hardy New Zealand bred , Martini - Henry won the VRC Derby , the Melbourne Cup and on the following Monday retained his undefeated record
by winning Mares ' Produce Stakes . Phar Lap winning the Melbourne Cup Race from Second Wind and Shadow King on 5 November 1930 . Phar Lap , the most famous
horse in the world of his day , won the 1930 Melbourne Cup at 11 / 8 odds on , the shortest priced favourite in the history of the race . He had to be hidden
away at Geelong before the race after an attempt was made to shoot him and only emerged an hour before the race time of the Cup . Phar Lap also competed in 1929
and 1931 , but came 3rd and 8th respectively , despite heavy favouritism in both years . There are a few legends of the first Aboriginal jockey to ride a
Melbourne Cup .
</item 5>

<item 6>
Melbourne Cup
The winner of this first Melbourne Cup race was a 16.3 hand bay stallion by the name of Archer in a time of 3.52. 00 , ridden by John Cutts , trained by Etienne
de Mestre , and leased ( and consequently raced in his own name ) by de Mestre . As a lessee de Mestre `` owned '' and was fully responsible for Archer during
the lease . Archer was leased from the `` Exeter Farm '' of Jembaicumbene near Braidwood , New South Wales . His owners were Thomas John `` Tom '' Roberts ( a
good school - friend of de Mestre 's ) , Rowland H. Hassall ( Roberts ' brother - in - law ) , and Edmund Molyneux Royds and William Edward Royds ( Roberts '
nephews ) . The inaugural Melbourne Cup of 1861 was an eventful affair when one horse bolted before the start , and three of the seventeen starters fell during
the race , two of which died . Archer , a Sydney `` outsider '' who drew scant favour in the betting , spread - eagled the field and defeated the favourite ,
and Victorian champion , Mormon by six lengths .
</item 6>

<item 7>
Melbourne Cup
00 , taking to two the number of Melbourne Cup wins by this horse . Archer had already won the 1862 AJC Queen Elizabeth Stakes in Randwick , Sydney , and
returned to win his second Melbourne Cup carrying 10 stone 2 pounds . He defeated a field of twenty starters by eight lengths , a record that has never been
beaten , and that was not matched for over 100 years . Mormon again running second . Winning the Melbourne Cup twice was a feat not repeated until more than
seventy years later when Peter Pan won the race in 1932 and 1934 , and winning the Melbourne Cup two years in a row was a feat not repeated until more than 30
years later when Rain Lover won in 1968 and 1969 . Archer travelled to Melbourne by steamboat yet again the next year ( 1863 ) . Despite his weight of 11 stone
4 pounds , Archer would have contested the third cup in 1863 , but due to a Victorian public holiday trainer Etienne de Mestre 's telegraphed acceptance form
arrived late , and Archer was scratched on a technicality .
</item 7>

<item 8>
Melbourne Cup
Volcanic Productions . p. 389 . ISBN 0 - 646 - 44865 - X . Jump up ^ Cavanough , Maurice , `` The Melbourne Cup '' , Jack Pollard P / L , North Sydney , 1976
Jump up ^ `` The Most Famous Racehorses in History '' . Retrieved 4 February 2011 . ^ Jump up to : Flemington Archived 14 July 2011 at the Wayback Machine .
Jump up ^ The Masters Touch , Racing with Etienne de Mestre , Winner of 5 Melbourne Cups by Keith W. Paterson , Published by Keith W. Paterson ( Nowra ) ( 2008
) ( ISBN 9780646500287 ) , Page 46 Jump up ^ Race May 13th 2008 09 : 34 ( 2008 - 05 - 13 ) . `` Aboriginal jockeys who won Melbourne Cup '' . Racingwrite.com .
Retrieved 2014 - 02 - 01 . Jump up ^ `` The wonder filly and a boy who carved their names into history '' . The Sydney Morning Herald . 1 November 2004 .
</item 8>

<item 9>
Melbourne Cup
The race was won by the George Hanlon trained 40 - 1 outsider Piping Lane ridden by John Letts and carrying only 48 kg . 1985 -- The first sponsored Melbourne
Cup , and the first million dollar Cup , with $650,000 for the winner . 1987 -- First female jockey to ride in the cup was Maree Lyndon on Argonaut Style .
Dunaden : 2011 Melbourne Cup winner , painted by Charles Church 1993 -- The Dermot Weld trained Irish gelding Vintage Crop became the first Northern hemisphere
trained horse to win the Melbourne Cup and the first Irish horse . 2001 -- Sheila Laxon , was the first woman trainer to officially win the Melbourne Cup .
However , Mrs. A. McDonald ( 1938 ) with Catalogue was really the first woman trainer to win . Women then could not be registered as trainers in Australia , and
it was her husband who was the registered trainer . Mrs. McDonald 's win was as a female trainer of a female owned horse . 2003 -- First Australian female
jockey to ride in the cup was Clare Lindop on Debben .
</item 9>

<item 10>
Melbourne Cup
Both horses had been stabled in Japan . Corowa , NSW trained `` Leica Falcon '' also was not be permitted to race in Victoria , despite Corowa being close to
the Victorian border . Leica Falcon was ordained as the new staying star of Australian racing in 2005 when he ran fourth in both the Caulfield Cup and in Makybe
Diva 's famous third Melbourne Cup victory . But serious leg injuries saw the horse not race for another 20 months . Efficient , the previous year 's VRC Derby
winner , won the race . In 2013 , Damien Oliver returned from an eight - month ban , after betting against his own mount at a previous race meet , to win his
3rd Melbourne cup . 180 degree panorama of the racecourse Timeline of Notable events ( edit ) 1861 - The very first Melbourne Cup was held with 17 runners . The
eventful race ( a horse bolted prior to the start and 3 horses fell during the race of which 2 had to be put down ) was won by Archer . 1862 - Archer became the
first horse to win the race twice .
</item 10>

<item 11>
Melbourne Cup
1966 , 1967 , 1974 , 1975 , 1977 , 1979 , 1990 , 1991 , 1996 , 1999 , 2008 ) 5 -- Etienne de Mestre ( 1861 , 1862 , 1867 , 1877 , 1878 ) 5 -- Lee Freedman (
1989 , 1992 , 1995 , 2004 , 2005 ) Most wins by an owner ( edit ) 6 -- Lloyd Williams ( 1981 , 1985 , 2007 , 2012 , 2016 , 2017 ) 4 -- John Tait ( 1866 , 1868 ,
1871 , 1872 ) 4 -- Etienne de Mestre ( 1861 * , 1862 * , 1867 * , 1878 ) * The winners of these years were leased . 4 -- Dato Tan Chin Nam ( 1974 , 1975 , 1996
, 2008 ) Other records ( edit ) Record winning time -- 3.16.
</item 11>

<item 12>
Melbourne Cup
He carried 53 lb ( 24 kg ) more than second placed horse Highborn . 1894 -- Strand starts were introduced to Flemington . 1896 -- The Melbourne Cup was first
filmed . This race was won by Newhaven . 1915 -- First woman owner to win was Mrs E.A. Widdis with Patrobas . 1916 -- The race was postponed until the following
Saturday . 1925 -- The first radio broadcast of the Melbourne Cup was made by the Australian Broadcasting Company . 1930 - The legendary Phar Lap won his
Melbourne Cup ( after a 3rd placing the previous year ) , as the shortest priced favourite in history and the only favourite to win at ' odds on ' ( 8 / 11 ) .
1931 -- The first year the totalisator operated at the Melbourne Cup . The Totalisator Agency Board was introduced in 1961 . It was also the last of 3 Melbourne
Cups that Phar Lap contested , where the handicappers allotted him 10 st 10 lb ( 68 kg ) , the heaviest weight ever carried in the race . He only managed to
finish 8th behind White Nose .
</item 12>

<item 13>
Melbourne Cup
Briseis was n't the only sensation surrounding the 1876 Melbourne Cup . Two months before the event , on Saturday 9 September , the City of Melbourne sailed for
Melbourne from Sydney with a cargo including 13 racehorses , many of whom were considered serious contenders for the Melbourne Cup . The following day the ship
ran into a savage storm and was hit by several rogue waves , with Nemesis ( the winner of the 1876 AJC Metropolitan Handicap in Randwick , Sydney and favourite
for the Cup , owned by John Moffat ) and Robin Hood ( another favourite , owned by Etienne de Mestre ) being among the 11 horses that were killed . Betting on
the big race was paralysed . To the dismay and anger of the public , bookmakers , showing no feeling , presented a purse ( loaded with coins ) to the captain as
token of their appreciation for his part in saving them many thousands of pounds in bets already laid on the favourites who had perished . Perhaps they should
have kept their money , however .
</item 13>

<item 14>
Melbourne Cup
2014 - Two horses die due to racing in the 2014 Melbourne Cup . Cup favourite Admire Rakti , who was carrying the heaviest weight since Think Big ( 1975 ) ,
died of heart failure in his stall after the race , and Araldo broke his leg and had to be euthanised after being spooked by a flag in the crowd after the race
. 2015 - First woman jockey to win the cup was Michelle Payne on Prince of Penzance who became only the 4th horse to win at odds of 100 - 1 . Red Cadeaux , the
only horse to finish 2nd in the race on 3 occasions , and a public favourite , did not finish due to a fetlock injury and unfortunately had to be euthanised 2
weeks later . 2016 - Lloyd Williams ( businessman ) becomes the first owner to have 5 Melbourne Cup winners and Jockey Kerrin McEvoy the Jockey with the
greatest timespan between his first and second Melbourne Cup winners ( 16 years between 2000 and 2016 ) as Almandin wins the cup narrowly over Heartbreak City .
</item 14>

<item 15>
Melbourne Cup
1 Melbourne Cup Tour 3 History 3.1 Early years 3.2 Recent years 3.3 Timeline of notable events 3.4 Public holiday 4 Results and records 4.1 Most wins by a horse
4.2 Most wins by a jockey 4.3 Most wins by a trainer 4.4 Most wins by an owner 4.5 Other records 5 Attendance 6 Off the track 7 See also 8 Notes 9 Further
reading 10 External links Qualifying and race conditions ( edit ) 1932 & 1934 winner Peter Pan ridden by jockey Darby Munro , won twice The race is a quality
handicap for horses 3 years old and over , run over a distance of 3,200 metres , on the first Tuesday in November at Flemington Racecourse . The minimum
handicap weight is 50 kg . There is no maximum weight , but the top allocated weight must not be less than 57 kg . The weight allocated to each horse is
declared by the VRC Handicapper in early September .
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
Jump up ^ `` ABC Bullion wins production rights for the prestigious Emirates Melbourne Cup Trophy '' . Retrieved 4 September 2017 . Jump up ^ Melbourne Cup Tour
Jump up ^ `` Melbourne Cup Tour : Melbourne Cup Carnival '' . Melbournecup.com. 2013 - 11 - 05 . Retrieved 2014 - 02 - 01 . ^ Jump up to : `` First Past the
Post : The Melbourne Cup of 1861 '' . Australian Dictionary of Biography . Retrieved 9 September 2013 . Jump up ^ `` How Some of Australia 's Top Races Got
Their Names '' . Logan Livestock Insurance Agency . Retrieved 9 September 2013 . ^ Jump up to : The Masters Touch , Racing with Etienne de Mestre , Winner of 5
Melbourne Cups by Keith W. Paterson , Published by Keith W. Paterson ( Nowra ) ( 2008 ) ( ISBN 9780646500287 ) Jump up ^ `` The history of the Cup dates back to
1861 , the resultant brain child of Captain Frederick Standish , one time VRC Chairman and former Chief Commissioner of Police in Victoria .
</item 17>

<item 18>
Melbourne Cup
The first jockey of Indigenous heritage to ride a Melbourne Cup winner was Frank Reys in 1973 on Gala Supreme , who had a Filipino father and a half -
Aboriginal mother . Recent years ( edit ) Wikinews has related news : Delta Blues wins 2006 Melbourne Cup Makybe Diva wins the Melbourne Cup Efficient wins
Melbourne Cup Viewed wins the 2008 Melbourne Cup The race has undergone several alterations in recent years , the most visible being the entry of many foreign -
trained horses . Most have failed to cope with the conditions ; the three successful `` foreign raids '' include two by Irish trainer Dermot K. Weld successful
in 1993 and 2002 , and one in 2006 by Katsumi Yoshida of Japan 's renowned Yoshida racing and breeding family . The attraction for foreigners to compete was ,
primarily , the low - profile change to the new `` quality handicap '' weighting system . The 1910 Melbourne Cup was won by Comedy King , the first foreign bred
horse to do so .
</item 18>

<item 19>
Melbourne Cup
Subsequent foreign bred horses to win Cup were Backwood 1924 ; Phar Lap 1930 ; Wotan 1936 Belldale Ball 1980 ; At Talaq 1986 ; Kingston Rule 1990 ; Vintage Crop
1993 ; Jeune 1994 ; Media Puzzle 2002 ; Makybe Diva 2003 , 2004 , 2005 ; Americain 2010 and Dunaden 2011 . The 1938 Melbourne Cup was won by trainer Mrs. Allan
McDonald , who conditioned Catalogue . Mrs McDonald was a successful trainer in New Zealand , however , at the time women were not allowed to compete as
trainers in Australia so her husband 's name was officially recorded as the winning trainer . The 2001 edition was won by New Zealand mare Ethereal , trained by
Sheila Laxon , the first woman to formally train a Melbourne Cup winner . She also won the Caulfield Cup , a 2,400 metre race also held in Melbourne , and
therefore has won the `` Cups Double '' .
</item 19>

<item 20>
Melbourne Cup
Maree Lyndon became the first female to ride in the Melbourne Cup , when she partnered Argonaut Style in 1987 , in which she ran second last in the 21 horse
field . In 2004 , Makybe Diva became the first mare to win two cups , and also the first horse to win with different trainers , after David Hall moved to Hong
Kong and transferred her to the Lee Freedman stables . The 2005 Melbourne Cup was held before a crowd of 106,479 . Makybe Diva made history by becoming the only
horse to win the race three times . Trainer Lee Freedman said after the race , `` Go and find the youngest child on the course , because that 's the only person
here who will have a chance of seeing this happen again in their lifetime . '' Due to the 2007 Australian Equine influenza outbreak , believed to have been
started by a horse brought into Australia from Japan , neither Delta Blues nor Pop Rock participated in the 2007 Melbourne Cup . Both horses had been stabled in
Japan .
</item 20>
=== END ITEM id=08837fe5476b6b6b ===

=== ITEM id=4ec5d7f7a879ce43 ===
Gold sentences and facts:
Sentence 0: Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.
  Fact 0.0: Remember the Titans is a 2000 American sports film
  Fact 0.1: Remember the Titans was produced by Jerry Bruckheimer
  Fact 0.2: Remember the Titans was directed by Boaz Yakin
Sentence 1: My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and Ray Walston, based on the 1960s television series of the same name in which Walston starred.
  Fact 1.0: My Favorite Martian is a 1999 American science fiction comedy film
  Fact 1.1: My Favorite Martian stars Christopher Lloyd
  Fact 1.2: My Favorite Martian stars Jeff Daniels
  Fact 1.3: My Favorite Martian stars Daryl Hannah
  Fact 1.4: My Favorite Martian stars Elizabeth Hurley
  Fact 1.5: My Favorite Martian stars Wallace Shawn
  Fact 1.6: My Favorite Martian stars Ray Walston
  Fact 1.7: My Favorite Martian is based on the 1960s television series of the same name
  Fact 1.8: Ray Walston starred in the 1960s television series My Favorite Martian
Sentence 2:  The film grossed $36.8 million domestically against a budget of $65 million.
  Fact 2.0: The film (My Favorite Martian) grossed $36.8 million domestically
  Fact 2.1: The film (My Favorite Martian) had a budget of $65 million

Retrieved items:
<item 1>
McFarland, USA
McFarland, USA (also known as McFarland) is a 2015 American sports drama film directed by Niki Caro, produced by Mark Ciardi and Gordon Gray, written by
Christopher Cleveland, Bettina Gilois and Grant Thompson with music composed by Antônio Pinto.

 The film was co-produced by Walt Disney Pictures and Mayhem Pictures.

 Based on the true story of a 1987 cross country team from a mainly Latino high school in McFarland, California, the film stars Kevin Costner as Jim White, the
school's coach, who leads the team to win a state championship.

 The film also stars Maria Bello and Morgan Saylor.
</item 1>

<item 2>
My Favorite Martian (film)
My Favorite Martian is a 1999 American science fiction comedy film starring Christopher Lloyd, Jeff Daniels, Daryl Hannah, Elizabeth Hurley, Wallace Shawn and
Ray Walston, based on the 1960s television series of the same name in which Walston starred.

 It was directed by Donald Petrie and written by Sherri Stoner and Deanna Oliver, based on the television series created by John L. Greene.

 Creatures were created by Amalgamated Dynamics from designs by Jordu Schell.

 The film grossed $36.8 million domestically against a budget of $65 million.
</item 2>

<item 3>
Honey, I Blew Up the Kid
Honey, I Blew Up the Kid is a 1992 American comedy science fiction film and the sequel to the 1989 film "Honey, I Shrunk the Kids".

 Directed by Randal Kleiser and released by Walt Disney Pictures, the film stars Rick Moranis, Marcia Strassman, Robert Oliveri and Amy O'Neill, who reprise
their roles as Wayne, Diane, Nick, and Amy Szalinski respectively, as well as newcomer Keri Russell as Mandy Park, Nick's love interest and babysitter of Adam,
the Szalinskis' new two-year-old son, whose accidental exposure to Wayne's new industrial-sized growth machine causes him to gradually grow to enormous size.

 Made only three years after "Honey, I Shrunk the Kids", this film is set five years after the events depicted in the previous film.

 It was filmed in 1991.
</item 3>

<item 4>
List of accolades received by True Grit
"True Grit" is a 2010 American Western film directed by the Coen brothers.

 It is the second adaptation of Charles Portis' 1968 novel of the same name, which was previously released in 1969 featuring John Wayne.

 The 2010 version stars Jeff Bridges, Hailee Steinfeld and Matt Damon.

 It was released by Paramount Pictures in the United States and Canada on December 22, 2010, grossing over USD $25.6 million at the box office, twice its
pre-release projections, in its opening weekend.

 Since then it has made over USD $171 million domestically and USD $249 million worldwide.

 The film was well received by movie critics, with an approval rating of 96 percent on the review aggregator Rotten Tomatoes.

 It has appeared in more than a dozen movie reviewers' Top Ten lists for the best movies of the year.
</item 4>

<item 5>
Naugle v. Philip Morris USA, Inc.
Naugle v. Philip Morris was a landmark 2009 court case in which a jury awarded the plaintiff Lucinda Naugle $300 million.

 The award included $56.6 million in compensatory damages for medical expenses and $244 million in punitive damages.

 At the time, the verdict was the largest award given to an individual suing a tobacco company, and was featured on NBC, ABC, 60 Minutes, and "The New York
Times".

 In 2012, the verdict amount for punitive damages was reduced to $36.8 million.
</item 5>

<item 6>
Freebie and the Bean
Freebie and the Bean is a 1974 American action-comedy film about two off-beat police detectives who wreak havoc in San Francisco attempting to bring down a
local organized crime boss.

 The picture, a precursor to the buddy cop film genre popularized a decade later, stars James Caan, Alan Arkin, Loretta Swit and Valerie Harper.

 Harper was nominated for the Golden Globe for New Star of the Year for playing the Hispanic wife of Alan Arkin.

 The film was directed by Richard Rush.

 An article in Rolling Stone magazine alleged that Stanley Kubrick called "Freebie and the Bean" the best film of 1974.

 Arkin and Caan would not appear in another movie together until the 2008 film adaptation of "Get Smart".
</item 6>

<item 7>
List of American films of 2004
A list of American films released in 2004. "

Million Dollar Baby" won the 2004 Academy Award for Best Picture and "Crash" won the 2005 Academy Award for Best Picture. "

The Aviator" won the BAFTA Award for Best Film and the Golden Globe Award for Best Motion Picture – Drama. "

Sideways" won the Golden Globe Award for Best Motion Picture – Musical or Comedy and the Satellite Award for Best Film – Musical or Comedy. "

Hotel Rwanda" won the Satellite Award for Best Film – Drama.
</item 7>

<item 8>
Tom Cruise filmography
Tom Cruise is an American actor and producer who made his film debut with a minor role in the 1981 romantic drama "Endless Love".

 Two years later he made his breakthrough by starring in the romantic comedy "Risky Business" (1983), which garnered Cruise his first nomination for the Golden
Globe Award for Best Actor – Motion Picture Musical or Comedy.

 In 1986, Cruise played a fighter pilot in the Tony Scott-directed action drama "Top Gun" (the highest-grossing film that year), and also starred opposite Paul
Newman in the Martin Scorsese-directed drama "The Color of Money".

 Two years later he played opposite Dustin Hoffman in the Academy Award for Best Picture-winning drama "Rain Man" (1988), and also appeared in the Golden
Raspberry Award for Worst Picture-winning romantic drama "Cocktail" (1988).

 In doing so Cruise became the first and only person as of 2014 to star in a Best Picture Oscar winner and a Worst Picture Razzie winner in the same year.
</item 8>

<item 9>
Underdog (film)
Underdog is a 2007 American family superhero comedy film based on the 1960s cartoon series of the same name.

 Directed by Frederik Du Chau and written by Joe Piscatella, Adam Rifkin, and Craig A. Williams, the film stars Jim Belushi, Peter Dinklage, John Slattery, and
Patrick Warburton with the voice talents of Jason Lee, Amy Adams, and Brad Garrett.

 Unlike the TV series, the Underdog character is portrayed as a regular dog rather than an anthropomorphic one.

 Underdog, voiced by Jason Lee, was played by a lemon beagle named Leo sporting a red sweater and a blue cape.

 The film grossed $65.3 million worldwide.
</item 9>

<item 10>
James Garner filmography
(1969) with Walter Brennan, "Murphy's Romance" (1985) with Sally Field, "Sunset" (1988) with Bruce Willis, "Maverick" (1994) with Mel Gibson and Jodie Foster,
"Divine Secrets of the Ya-Ya Sisterhood" (2002), and "The Notebook" (2004) with Ryan Gosling and Rachel McAdams.

 His television series credits include portraying Bret Maverick in "Maverick" (1957–1962) and "Bret Maverick" (1981–1982), Jim Rockford in "The Rockford Files"
(1974–1980), and Jim Egan in "8 Simple Rules" (2003–2005).
</item 10>

<item 11>
Managed Money
Managed Money is a 1934 short comedy film directed by Charles Lamont.

 The film stars Frank Coghlan Jr. and Shirley Temple.

 It was also known as "Frolics of Youth" and "Measured Money".

 This was the second film in which Temple starred as Mary Lou.

 The film tells the story of Sonny and Sid prospecting for gold to pay for their military academy education.

 Sonny's sister, Mary Lou stows away in the back of their car.

 Eventually, they meet an inventor who helps them financially.
</item 11>

<item 12>
Just Friends
Just Friends is a 2005 American romantic comedy film directed by Roger Kumble, written by Adam 'Tex' Davis and starring Ryan Reynolds, Amy Smart, Anna Faris,
Chris Klein and Christopher Marquette.

 The plot focuses on a formerly overweight high school nerd (Reynolds) who attempts to free himself from the friend zone after reconnecting with his lifelong
crush and best friend (Smart) while visiting his hometown for Christmas.
</item 12>

<item 13>
Superman Returns
Superman Returns is a 2006 American superhero film directed and produced by Bryan Singer.

 It is based on the DC Comics character Superman and serves as an homage sequel to the motion pictures "Superman" (1978) and "Superman II" (1980), while
ignoring the events of "Superman III" (1983) and "" (1987).

 The film stars Brandon Routh as Clark Kent/Superman, Kate Bosworth as Lois Lane, Kevin Spacey as Lex Luthor, with James Marsden, Frank Langella, and Parker
Posey.

 The film tells the story of the title character returning to Earth after a five-year absence.

 He finds that his love interest Lois Lane has moved on with her life, and that his archenemy Lex Luthor is plotting a scheme that will destroy Superman and the
world.
</item 13>

<item 14>
Titan A.E.
Titan A.E. is a 2000 American animated science fiction film directed by Don Bluth and Gary Goldman.

 Its title refers to the spacecraft central to the plot, with "A.E." meaning "After Earth".

 It stars Matt Damon, Bill Pullman, John Leguizamo, Nathan Lane, Janeane Garofalo and Drew Barrymore.

 The film's animation technique combines traditional hand-drawn animation and extensive use of computer generated imagery.

 Its working title was "Planet Ice".

 It was theatrically released on June 16, 2000, by 20th Century Fox and was the final film for Fox Animation Studios.

 The film grossed $36.8 million on a $75–$90 million budget, making a $100-million loss for the studio.
</item 14>

<item 15>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 15>

<item 16>
Heavyweights
Heavyweights is a 1995 American comedy-drama film directed by Steven Brill and written by Brill with Judd Apatow.

 The film centers around a fat camp for kids that is taken over by a fitness guru named Tony Perkis (Ben Stiller).
</item 16>

<item 17>
Reunion (1989 film)
The story is centred on the "enchanted friendship" of two teenagers in 1933 Germany.

 Hans Strauss (Christien Anholt) is the son of a Jewish doctor and Konradin Von Lohenburg (Samuel West) is from an aristocratic family.

 The background is the rise of Nazism.

 Jason Robards plays the older Hans in the 1970s as he prepares to travel to Germany for the first time since the 1930s.

 The film was shot on location in Berlin, New York and Stuttgart.

 "Reunion" was nominated for a Golden Palm at the 1989 Cannes Film Festival.
</item 17>

<item 18>
Million Dollar Arm
Million Dollar Arm is a 2014 American biographical sports drama film directed by Craig Gillespie and produced by Walt Disney Pictures from a screenplay written
by Thomas McCarthy.

 The film is based on the true story of baseball pitchers Rinku Singh and Dinesh Patel who were discovered by sports agent J. B. Bernstein after winning a
reality show competition.
</item 18>

<item 19>
Remember the Titans
Remember the Titans is a 2000 American sports film produced by Jerry Bruckheimer and directed by Boaz Yakin.

 The screenplay, written by Gregory Allen Howard, is based on the true story of African-American coach Herman Boone, portrayed by Denzel Washington, and his
attempt to integrate the T. C. Williams High School football team in Alexandria, Virginia, in 1971.

 Will Patton portrays Bill Yoast, Boone's assistant coach.

 Real-life athletes Gerry Bertier and Julius Campbell are portrayed by Ryan Hurst and Wood Harris, respectively.
</item 19>

<item 20>
Mercury Rising
Mercury Rising is a 1998 American political action thriller film starring Bruce Willis and Alec Baldwin.

 Directed by Harold Becker, the movie is based on Ryne Douglas Pearson's 1996 novel originally published as "Simple Simon".

 Willis plays Art Jeffries, an undercover FBI agent who protects a 9-year-old boy with autism who is targeted by government assassins after he cracks a top
secret government code.
</item 20>
=== END ITEM id=4ec5d7f7a879ce43 ===

=== ITEM id=146228745d6d95a9 ===
Gold sentences and facts:
Sentence 0: Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece , usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 0.0: Sanitary napkins are also called sanitary towels or pads.
  Fact 0.1: Sanitary napkins are rectangular pieces of material worn attached to the underwear to absorb menstrual flow.
  Fact 0.2: Sanitary napkins are often given an adhesive backing to hold the pad in place.
  Fact 0.3: Disposable sanitary pads may contain wood pulp or gel products.
  Fact 0.4: Disposable sanitary pads usually have a plastic lining and are bleached.
  Fact 0.5: Tampons are disposable cylinders of treated rayon / cotton blends or all-cotton fleece.
  Fact 0.6: Tampons are usually bleached.
  Fact 0.7: Tampons are inserted into the vagina to absorb menstrual flow.
  Fact 0.8: Disposable menstrual cups are made of soft plastic.
  Fact 0.9: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 0.10: Disposable menstrual cups are worn inside the vagina.
  Fact 0.11: Disposable menstrual cups collect menstrual flow.
Sentence 1: Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped device worn inside the vagina to collect menstrual flow .
  Fact 1.0: Disposable menstrual cups are made of soft plastic.
  Fact 1.1: Disposable menstrual cups are a firm, flexible, cup-shaped device.
  Fact 1.2: Disposable menstrual cups are worn inside the vagina.
  Fact 1.3: Disposable menstrual cups collect menstrual flow.
Sentence 2: Menstrual cups -- A firm , flexible bell - shaped device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
  Fact 2.0: Menstrual cups are a firm, flexible, bell-shaped device.
  Fact 2.1: Menstrual cups are worn inside the vagina.
  Fact 2.2: Menstrual cups collect menstrual flow.
  Fact 2.3: Menstrual cups are usually made of silicone.
  Fact 2.4: Menstrual cups can last 5 years or longer.

Retrieved items:
<item 1>
Menstruation
Secular culture Anthropologists , Lock and Nguyen ( 2010 ) , have noted that the heavy medicalization of the reproductive life - stages of women in the West ,
mimic power structures that are deemed , in other cultural practices , to function as a form of `` social control '' . Medicalization of the stages of women 's
lives , such as birth and menstruation , has enlivened a feminist perspective that investigates the social implications of biomedicine 's practice . `` ( C )
ultural analysis of reproduction ... attempts to show how women ... exhibit resistance and create dominant alternative meanings about the body and reproduction
to those dominant among the medical profession . '' Other In some parts of South Asia , women are isolated during menstruation . In 2005 , in Nepal , the
Supreme Court abolished the practice of chhaupadi , keeping women in cow - sheds during menstruation . Sexual activity Sexual intercourse during menstruation
does not cause damage in and of itself , but the woman 's body is more vulnerable during this time .
</item 1>

<item 2>
Menstruation
This is in part due to the segregation of male and female peers during educational sessions . Failure to teach an accurate understanding of menstruation to
students of all genders has social implications for gendered relationships and the objectification of women 's bodies . Discomfort arises when students do not
have access to the same information , reinforcing the belief `` that menstruation is gross and should be kept hidden '' . Girls are encouraged to conceal the
fact that they may be menstruating in order to be considered desirable . Sexual harassment and teasing about menstruation cause girls anxiety as they must
struggle to ensure that they give no sign of menstruation . Effective educational programs are essential to providing children and adolescents with clear and
accurate information about menstruation . Several education and sexual health experts have studied the key features necessary for such programs . Some experts
maintain that schools are an appropriate place for menstrual education to take place because they are an institution that young people attend consistently .
Schools are intended to expand students ' knowledge and thus serve as an appropriate site for conveying menstrual education . Other experts argue that programs
led by peers or third - party agencies are more effective than those taught in the school classroom .
</item 2>

<item 3>
Menstruation
4 Christianity 5.1. 5 Secular culture 5.1. 6 Other 5.2 Sexual activity 5.3 Education 5.4 Cost 6 Evolution 7 See also 8 References 9 Further reading 10 External
links Onset and frequency Diagram illustrating how the uterus lining builds up and breaks down during the menstrual cycle . The first menstrual period occurs
after the onset of pubertal growth , and is called menarche . The average age of menarche is 12 to 15 . However , it may start as early as eight . The average
age of the first period is generally later in the developing world , and earlier in the developed world . The average age of menarche has changed little in the
United States since the 1950s . Menstruation is the most visible phase of the menstrual cycle and its beginning is used as the marker between cycles . The first
day of menstrual bleeding is the date used for the last menstrual period ( LMP ) .
</item 3>

<item 4>
Menstruation
The egg is released from an ovary around day fourteen in the cycle ; the thickened lining of the uterus provides nutrients to an embryo after implantation . If
pregnancy does not occur , the lining is released in what is known as menstruation . Contents ( hide ) 1 Onset and frequency 2 Health effects 2.1 Cramps 2.2
Mood and behavior 2.3 Bleeding 2.4 Menstrual disorders 3 Ovulation suppression 3.1 Birth control 3.2 Breastfeeding 4 Menstrual management 4.1 Disposable
products 4.2 Reusable products 4.3 Non-commercial items 5 Society and culture 5.1 Traditions and taboos 5.1. 1 Islam 5.1. 2 Judaism 5.1. 3 Hinduism 5.1. 4
Christianity 5.1. 5 Secular culture 5.1.
</item 4>

<item 5>
Menstruation
Menstrual products ( also called `` feminine hygiene '' products ) are made to absorb or catch menstrual blood . A number of different products are available -
some are disposable , some are reusable . Where women can afford it , items used to absorb or catch menses are usually commercially manufactured products .
Disposable products Disposable sanitary napkin Tampon in plastic applicator Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of
material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood
pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece ,
usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped
device worn inside the vagina to collect menstrual flow . Reusable products Menstrual cup Cloth menstrual pad Menstrual cups -- A firm , flexible bell - shaped
device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
</item 5>

<item 6>
Menstruation
Scotland is the first country to ban period poverty . In 2015 a petition was put forward in England seeking the elimination of the 5 % `` tampon tax '' . The
government voted in favour but it has yet to be implemented due to Brexit complications . In England , one in ten women between 14 and 21 can not afford
menstrual management products . In the United States , nine states have eliminated the tampon tax , and seven states have introduced legislation . In January
2018 , California rejected a proposal to eliminate tampon tax . Evolution All female placental mammals have a uterine lining that builds up when the animal is
fertile , but it is dismantled when the animal is infertile . Most female mammals have an estrous cycle , yet only primates ( including humans ) , several
species of bats , and elephant shrews have a menstrual cycle . ( Killer whales , Orcinus orca , are one of the few species to experience menopause . ) Some
anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle .
</item 6>

<item 7>
Menstruation
The intention behind this decision was the hope of the inventor , John Rock , to win approval for his invention from the Roman Catholic Church . That attempt
failed , but the 28 - day cycle remained the standard when the pill became available to the public . There is debate among medical researchers about the
potential long - term impacts of these practices upon female health . Some researchers point to the fact that historically , females have had far fewer
menstrual periods throughout their lifetimes , a result of shorter life expectancies , as well as a greater length of time spent pregnant or breast - feeding ,
which reduced the number of periods experienced by females . These researchers believe that the higher number of menstrual periods by females in modern
societies may have a negative impact upon their health . On the other hand , some researchers believe there is a greater potential for negative impacts from
exposing females perhaps unnecessarily to regular low doses of synthetic hormones over their reproductive years . Breastfeeding Main article : Lactational
amenorrhea method Breastfeeding causes negative feedback to occur on pulse secretion of gonadotropin - releasing hormone ( GnRH ) and luteinizing hormone ( LH )
.
</item 7>

<item 8>
Menstruation
sex Life span Prenatal development / Sexual dimorphism / Sexual differentiation ( Feminization Virilization ) Puberty ( Gonadarche Pubarche Menarche Spermarche
Adrenarche ) Maternal age / Paternal age Climacteric ( Menopause Late - onset hypogonadism ) Tanner scale Egg Ovum Oviposition Oviparity Ovoviviparity Vivipary
Reproductive endocrinology and infertility Hypothalamic -- pituitary -- gonadal axis Hypothalamic -- pituitary -- prolactin axis Andrology Hormone Breast
Thelarche Breast development Lactation Breastfeeding Menstrual cycle Events and phases Menstruation Follicular phase Ovulation Luteal phase Life stages Menarche
Menopause Tracking Signs Basal body temperature Cervical mucus Mittelschmerz Systems Fertility awareness Calendar - based methods Billings Ovulation Method
Creighton Model Suppression Extended cycle combined hormonal contraceptive Lactational amenorrhea Disorders Amenorrhea Anovulation Dysmenorrhea Hypomenorrhea
Irregular menstruation Menometrorrhagia Menorrhagia Metrorrhagia Oligomenorrhea Related events
</item 8>

<item 9>
Menstruation
This may be due to the use of small group interactions , the ability of these programs to target specific populations , or the possibility that many teenagers
choose to participate voluntarily in these programs , rather than being mandated to attend school programs . Cost Further information : Tampon tax The cost of
commercial products for menstrual management is considered to be unacceptably high for many women . At least half a million women across the world do not have
enough money to adequately afford these products . This can result in missing school or even dropping out . Known as `` period poverty '' this situation has
resulted in efforts to eliminate taxes on these products . A study by the WHO and UNICEF showed that one out of five women in Scotland have been forced to
improvise with items including toilet paper and old clothes due to the high cost of commercial products . In July 2017 , a pilot program began in Scotland to
have free sanitary products available at schools and food banks for women who can not afford them . Further to this half year pilot program , Scotland 's
opposition Labour Party intends to introduce a bill to make this permanent . Scotland is the first country to ban period poverty .
</item 9>

<item 10>
Menstruation
Menstruation - wikipedia Menstruation Jump to : navigation , search This article is about humans . For other mammals , see Menstruation ( mammal ) . Figure
showing the progression of the menstrual cycle and the different hormones contributing to it . Menstruation , also known as a period or monthly , is the regular
discharge of blood and mucosal tissue ( known as menses ) from the inner lining of the uterus through the vagina . The first period usually begins between
twelve and fifteen years of age , a point in time known as menarche . However , periods may occasionally start as young as eight years old and still be
considered normal . The average age of the first period is generally later in the developing world , and earlier in the developed world . The typical length of
time between the first day of one period and the first day of the next is 21 to 45 days in young women , and 21 to 31 days in adults ( an average of 28 days ) .
Bleeding usually lasts around 2 to 7 days . Menstruation stops occurring after menopause , which usually occurs between 45 and 55 years of age .
</item 10>

<item 11>
Menstruation
Problems with concentration and memory may occur . There may also be depression or anxiety . This is part of premenstrual syndrome ( PMS ) and is estimated to
occur in 20 to 30 % of women . In 3 to 8 % it is severe . More severe symptoms of anxiety or depression may be signs of premenstrual dysphoric disorder ( PMDD )
. Rarely , in individuals who are susceptible , menstruation may be a trigger for menstrual psychosis . Extreme psychological stress can also result in periods
stopping . Bleeding The average volume of menstrual fluid during a monthly menstrual period is 35 milliliters ( 2.4 tablespoons of menstrual fluid ) with 10 --
80 milliliters ( 1 -- 6 tablespoons of menstrual fluid ) considered typical . Menstrual fluid is the correct name for the flow , although many people prefer to
refer to it as menstrual blood . Menstrual fluid contains some blood , as well as cervical mucus , vaginal secretions , and endometrial tissue . Menstrual fluid
is reddish - brown , a slightly darker color than venous blood . About half of menstrual fluid is blood .
</item 11>

<item 12>
Menstruation
Depending on the strength of the negative feedback , breastfeeding women may experience complete suppression of follicular development , follicular development
but no ovulation , or normal menstrual cycles may resume . Suppression of ovulation is more likely when suckling occurs more frequently . The production of
prolactin in response to suckling is important to maintaining lactational amenorrhea . On average , women who are fully breastfeeding whose infants suckle
frequently experience a return of menstruation at fourteen and a half months postpartum . There is a wide range of response among individual breastfeeding women
, however , with some experiencing return of menstruation at two months and others remaining amenorrheic for up to 42 months postpartum . Menstrual management
Main article : Feminine hygiene Further information : Menstrual hygiene day Menstruation is managed by menstruating women to avoid damage to clothing or to
accord with norms of public life . Menstrual management practices range from medical suppression of menstruation , through wearing special garments or other
items , washing or avoidance of washing , disposal and laundry of stained materials , to separation of menstruators to particular places or activities .
</item 12>

<item 13>
Menstruation
Vaginal pH is higher and thus less acidic than normal , the cervix is lower in its position , the cervical opening is more dilated , and the uterine endometrial
lining is absent , thus allowing organisms direct access to the bloodstream through the numerous blood vessels that nourish the uterus . All these conditions
increase the chance of infection during menstruation . Education Menstruation education is frequently taught in combination with sex education in the US ,
although one study suggests that girls would prefer their mothers to be the primary source of information about menstruation and puberty . A Nigerian study
showed the following breakdown in menstruation education : `` parents of 56.1 % , friends of 53.18 % , books of 45.56 % , teachers of 44.15 % , internet of
45.19 % , and health centers of 54.14 % '' held the most influence in terms of menstruation education . Information about menstruation is often shared among
friends and peers , which may promote a more positive outlook on puberty . The quality of menstrual education in a society determines the accuracy of people 's
understanding of the process .
</item 13>

<item 14>
Menstruation
PMID 8693059 . Jump up ^ Kathleen O'Grady ( 2000 ) . `` Is Menstruation Obsolete ? '' . The Canadian Women 's Health Network . Archived from the original on 13
February 2007 . Retrieved 21 January 2007 . Jump up ^ Desmond Morris ( 1997 ) . `` The Human Sexes '' . Cambridge University Press . Jump up ^ Chris Knight (
1991 ) . Blood relations : menstruation and the origins of culture . New Haven , Conn : Yale University Press . ISBN 0 - 300 - 06308 - 3 . Jump up ^ Adams ,
Cecil ( 20 December 2002 ) . `` Does menstrual synchrony really exist ? '' . The Straight Dope . The Chicago Reader . Archived from the original on 15 September
2008 . Retrieved 10 January 2007 . Further reading Howie , Gillian ; Shail , Andrew ( 2005 ) . Menstruation : A Cultural History . Palgrave Macmillan .
</item 14>

<item 15>
Menstruation
Some anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle . However , anthropologist Beverly Strassmann has
proposed that the energy savings of not having to continuously maintain the uterine lining more than offsets energy cost of having to rebuild the lining in the
next fertility cycle , even in species such as humans where much of the lining is lost through bleeding ( overt menstruation ) rather than reabsorbed ( covert
menstruation ) . Many have questioned the evolution of overt menstruation in humans and related species , speculating on what advantage there could be to losing
blood associated with dismantling the endometrium , rather than absorbing it , as most mammals do . Humans do , in fact , reabsorb about two - thirds of the
endometrium each cycle . Strassmann asserts that overt menstruation occurs not because it is beneficial in itself . Rather , the fetal development of these
species requires a more developed endometrium , one which is too thick to reabsorb completely . Strassman correlates species that have overt menstruation to
those that have a large uterus relative to the adult female body size .
</item 15>

<item 16>
Menstruation
- K. , 2010 . An Anthropology of Biomedicine . Oxford : Wiley - Blackwell . Jump up ^ Sushil Sharma , `` Women hail menstruation ruling '' Archived 31 August
2010 at the Wayback Machine. , BBC News , 15 September 2005 . Jump up ^ Ann Intern Med. 1982 Jun ; 96 ( 6 Pt 2 ) : 921 -- 3 . `` Vaginal physiology during
menstruation . '' Jump up ^ Oettel , Michael ; Schillinger , Ekkehard ( 6 December 2012 ) . Estrogens and Antiestrogens II : Pharmacology and Clinical
Application of Estrogens and Antiestrogen . Springer Science & Business Media . p. 355 . ISBN 9783642601071 . Archived from the original on 16 January 2017 .
Jump up ^ Sooki , Zahra ; Shariati , Mohammad ; Chaman , Reza ; Khosravi , Ahmad ; Effatpanah , Mohammad ; Keramat , Afsaneh ( 2016 - 02 - 20 ) .
</item 16>

<item 17>
Menstruation
Menstrual cups are usually made of silicone and can last 5 years or longer . Reusable cloth pads -- Pads that are made of cotton ( often organic ) , terrycloth
, or flannel , and may be handsewn ( from material or reused old clothes and towels ) or storebought . Padded panties or period - proof underwear -- Reusable
cloth ( usually cotton ) underwear with extra absorbent layers sewn in to absorb flow . Some also use patented technology to be leak resistant , such as the
brand THINX . Sea sponges -- Natural sponges , worn internally like a tampon to absorb menstrual flow . Blanket , towel -- ( also known as a draw sheet ) --
large reusable piece of cloth , most often used at night , placed between legs to absorb menstrual flow . Non-commercial items In developing countries , many
poor women can not afford commercial feminine hygiene products . Instead , they use materials found in the environment or other improvised materials .
</item 17>

<item 18>
Menstruation
( 2012 ) . Menstrual hygiene matters - A resource for improving menstrual hygiene around the world Archived 24 September 2015 at the Wayback Machine ...
WaterAid , UK Jump up ^ Chin , L. ( 2014 ) Period of shame - The Effects of Menstrual Hygiene Management on Rural Women and Girls ' Quality of Life in
Savannakhet , Laos ( Master 's thesis ) LUMID International Master programme in applied International Development and Management
http://lup.lub.lu.se/student-papers/record/4442938 ( accessed 10 August 2015 ) Jump up ^ `` The Emergence of Metaformic Consciousness '' . www.metaformia.org .
Retrieved 2018 - 01 - 17 . Jump up ^ `` The Golden Bough : a study of magic and religion , by Sir James George Frazer : LX . Between Heaven and Earth '' .
ebooks.adelaide.edu.au . Archived from the original on 14 July 2014 . ^ Jump up to : Lock , M. & Nguyen , V. - K. , 2010 . An Anthropology of Biomedicine .
</item 18>

<item 19>
Menstruation
Instead , they use materials found in the environment or other improvised materials . Absorption materials that may be used by women who can not afford anything
else include : sand , ash , small hole in earth , cloth , whole leaf , leaf fibre ( such as water hyacinth , banana , papyrus , cotton fibre ) , paper ( toilet
paper , re-used newspaper , pulped and dried paper ) , animal pelt e.g. goat skin , double layer of underwear , skirt or sari . Society and culture Amra Padatik
India , celebration of Menstrual Hygiene Day in India Traditions and taboos Main article : Culture and menstruation Further information : Menstrual taboo Many
religions have menstruation - related traditions . Islam Islam prohibits sexual contact with women during menstruation in the 2nd chapter of the Quran . Women
are exempted from Salah ( prayer ) . They are also prohibited from fasting and obligatory fasts of Ramadan are to be performed during other days . During menses
pilgrimages are allowed ; however , circumambulation of the Kaaba is prohibited and is to be performed during other times .
</item 19>

<item 20>
Menstruation
Many now argue to describe menstruation in simple terminology , including : Cycle regularity ( irregular , regular , or absent ) Frequency of menstruation (
frequent , normal , or infrequent ) Duration of menstrual flow ( prolonged , normal , or shortened ) Volume of menstrual flow ( heavy , normal , or light )
Dysfunctional uterine bleeding is a hormonally caused bleeding abnormality . Dysfunctional uterine bleeding typically occurs in premenopausal women who do not
ovulate normally ( i.e. are anovulatory ) . All these bleeding abnormalities need medical attention ; they may indicate hormone imbalances , uterine fibroids ,
or other problems . As pregnant women may bleed , a pregnancy test forms part of the evaluation of abnormal bleeding . Women who had undergone female genital
mutilation ( particularly type III - infibulation ) a practice common in parts of Africa , may experience menstrual problems , such as slow and painful
menstruation , that is caused by the near - complete sealing off of the vagina .
</item 20>
=== END ITEM id=146228745d6d95a9 ===
