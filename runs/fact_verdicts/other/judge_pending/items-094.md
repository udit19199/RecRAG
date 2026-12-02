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

=== ITEM id=680f7165dad27c1a ===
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
Bart Cummings won a record 12 Melbourne Cups, culminating with Viewed in 2008. Martini-Henry won the Derby and Cup in 1883. Phar Lap’s 1930 victory came as the
shortest-priced favourite ever, after a threat to his life; he placed third in 1929 and eighth in 1931. Highlights include Makybe Diva’s unprecedented third win
(2005), Americain’s first French-trained victory (2010), Gai
</item 1>

<item 2>
Melbourne Cup
1 Melbourne Cup Tour 3 History 3.1 Early years 3.2 Recent years 3.3 Timeline of notable events 3.4 Public holiday 4 Results and records 4.1 Most wins by a horse
4.2 Most wins by a jockey 4.3 Most wins by a trainer 4.4 Most wins by an owner 4.5 Other records 5 Attendance 6 Off the track 7 See also 8 Notes 9 Further
reading 10 External links Qualifying and race conditions ( edit ) 1932 & 1934 winner Peter Pan ridden by jockey Darby Munro , won twice The race is a quality
handicap for horses 3 years old and over , run over a distance of 3,200 metres , on the first Tuesday in November at Flemington Racecourse . The minimum
handicap weight is 50 kg . There is no maximum weight , but the top allocated weight must not be less than 57 kg . The weight allocated to each horse is
declared by the VRC Handicapper in early September .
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
However , in the past far larger numbers were allowed - the largest field ever raced was 39 runners in 1890 . Quarantine ( edit ) International horses ( New
Zealand not included ) that are entered for the Melbourne Cup must undergo quarantine in an approved premises in their own country for a minimum period of 14
days before travelling to Australia . The premises must meet the Australian Government Standards . The Werribee International Horse Centre at Werribee
racecourse is the Victorian quarantine station for international horses competing in the Melbourne Spring Racing Carnival . The facility has stabling for up to
24 horses in five separate stable complexes and is located 32 km from the Melbourne CBD . Prize money and trophies ( edit ) Prize money ( edit ) The total prize
money for the 2017 race is A $ 6,200,000 , plus trophies valued at $175,000 . The first 10 past the post receive prizemoney , with the winner being paid $3.6
million , second $900,000 , third $450,000 , fourth $250,000 , fifth $175,000 , with sixth through to tenth place earning $125,000 .
</item 4>

<item 5>
Melbourne Cup
The race was won by the George Hanlon trained 40 - 1 outsider Piping Lane ridden by John Letts and carrying only 48 kg . 1985 -- The first sponsored Melbourne
Cup , and the first million dollar Cup , with $650,000 for the winner . 1987 -- First female jockey to ride in the cup was Maree Lyndon on Argonaut Style .
Dunaden : 2011 Melbourne Cup winner , painted by Charles Church 1993 -- The Dermot Weld trained Irish gelding Vintage Crop became the first Northern hemisphere
trained horse to win the Melbourne Cup and the first Irish horse . 2001 -- Sheila Laxon , was the first woman trainer to officially win the Melbourne Cup .
However , Mrs. A. McDonald ( 1938 ) with Catalogue was really the first woman trainer to win . Women then could not be registered as trainers in Australia , and
it was her husband who was the registered trainer . Mrs. McDonald 's win was as a female trainer of a female owned horse . 2003 -- First Australian female
jockey to ride in the cup was Clare Lindop on Debben .
</item 5>

<item 6>
The Melbourne Cup, conceived by Frederick Standish and first run at Flemington in 1861, is Australia’s premier 3,200-metre handicap, held on the first Tuesday
in November. Archer won the first two Cups; later milestones include Briseis’s 1876 triumph, Phar Lap’s 1930 win, Makybe Diva’s unprecedented three victories,
and Michelle Payne’s 2015 win as the first female jockey. Kingston Rule holds the 3:16
</item 6>

<item 7>
Melbourne Cup
Most runners -- 39 ( 1890 ) Fewest runners -- 7 ( 1863 ) Most attempts -- Shadow King made six attempts to win the cup in seven years between 1929 and 1935 . He
ran 6th , 3rd , 2nd , 3rd , 2nd and 4th . Attendance ( edit ) The horse show as well as fashion show of Melbourne Cup takes place on the lawn The event is one
of the most popular spectator events in Australia , with sometimes over 110,000 people , some dressed in traditional formal raceday wear and others in all
manner of exotic and amusing costumes , attending the race . The record crowd was 122,736 in 2003 . The 1926 running of the Cup was the first time the 100,000
mark had been passed . Today the record at Flemington is held by the 2006 Victoria Derby when almost 130,000 attended . In 2007 , a limit was placed on the
Spring Carnival attendance at Flemington Racecourse and race - goers are now required to pre-purchase tickets .
</item 7>

<item 8>
Melbourne Cup
He only managed to finish 8th behind White Nose . 1941 - Skipton would be the last 3yo to win the race until 2017 . At the time 3yo 's had won more Melbourne
Cups than any other age group , but changes to qualifying conditions resulted in less 3 yo 's contesting the race . 1942 -- 44 -- The Melbourne Cup was run on
Saturdays during the war years . 1948 -- The photo finish camera was first used in Melbourne Cup . Rimfire beat Dark Marne . However , many on - course punters
believe the result should have been reversed , and it was later found that the camera was incorrectly aligned . 1958 -- The first Cup start from starting stalls
. 1960 -- For the first time the race was televised live to Sydney . 1962 -- `` Fashions on the Field '' was first held at the Carnival . 1972 - The Melbourne
Cup distance was updated to the metric 3,200 metres from the previous imperial distance of 2 miles which meant the race effectively became 18.6 metres shorter .
</item 8>

<item 9>
Melbourne Cup
The first jockey of Indigenous heritage to ride a Melbourne Cup winner was Frank Reys in 1973 on Gala Supreme , who had a Filipino father and a half -
Aboriginal mother . Recent years ( edit ) Wikinews has related news : Delta Blues wins 2006 Melbourne Cup Makybe Diva wins the Melbourne Cup Efficient wins
Melbourne Cup Viewed wins the 2008 Melbourne Cup The race has undergone several alterations in recent years , the most visible being the entry of many foreign -
trained horses . Most have failed to cope with the conditions ; the three successful `` foreign raids '' include two by Irish trainer Dermot K. Weld successful
in 1993 and 2002 , and one in 2006 by Katsumi Yoshida of Japan 's renowned Yoshida racing and breeding family . The attraction for foreigners to compete was ,
primarily , the low - profile change to the new `` quality handicap '' weighting system . The 1910 Melbourne Cup was won by Comedy King , the first foreign bred
horse to do so .
</item 9>

<item 10>
In 1876, a storm struck the City of Melbourne while it carried 13 racehorses from Sydney; 11 died, including Cup favourites Nemesis and Robin Hood, temporarily
paralysing betting. Bookmakers controversially rewarded the captain for saving them money. The outsider Briseis then won the Cup by a length. Trainer Etienne de
Mestre won again with Chester in 1877 and Calamia in 1878, bringing his total to five Melbourne Cups—a record
</item 10>

<item 11>
Melbourne Cup
Bart Cummings , regarded as the best Australian horse trainer of all time , went on to win 12 Melbourne Cups to 2008 . Martini - Henry , the 1883 Melbourne Cup
winner In 1883 , the hardy New Zealand bred , Martini - Henry won the VRC Derby , the Melbourne Cup and on the following Monday retained his undefeated record
by winning Mares ' Produce Stakes . Phar Lap winning the Melbourne Cup Race from Second Wind and Shadow King on 5 November 1930 . Phar Lap , the most famous
horse in the world of his day , won the 1930 Melbourne Cup at 11 / 8 odds on , the shortest priced favourite in the history of the race . He had to be hidden
away at Geelong before the race after an attempt was made to shoot him and only emerged an hour before the race time of the Cup . Phar Lap also competed in 1929
and 1931 , but came 3rd and 8th respectively , despite heavy favouritism in both years . There are a few legends of the first Aboriginal jockey to ride a
Melbourne Cup .
</item 11>

<item 12>
The Melbourne Cup, inaugurated in 1861, is Australia’s premier annual Thoroughbred handicap race, run over 3,200 metres on turf at Flemington Racecourse,
Melbourne. Open to horses aged three and older, it takes place at 3 pm on the first Tuesday in November during the Melbourne Spring Racing Carnival. The 2017
purse was A$6.2 million. Known as “the race that stops a nation,” it draws widespread attention and betting in Australia and New
</item 12>

<item 13>
Leica Falcon, trained in Corowa, was barred from racing in Victoria despite the town’s proximity to the border. After finishing fourth in both the 2005
Caulfield Cup and Melbourne Cup, serious leg injuries sidelined him for 20 months; Efficient, the previous year’s VRC Derby winner, won the Cup. In 2013, Damien
Oliver returned from an eight-month ban to claim his third Melbourne Cup. The first Cup, in 1861, had 17 runners and was
</item 13>

<item 14>
Melbourne Cup
Prizemoney is distributed to the connections of each horse in the ratio of 85 percent to the owner , 10 percent to the trainer and 5 percent to the jockey . The
1985 Melbourne Cup , won by `` What a Nuisance '' , was the first race run in Australia with prize money of $1 million . The Cup currently has a $500,000 bonus
for the owner of the winner if it has also won the group one Irish St. Leger run the previous September . Melbourne Cup Year Prize Money 2017 $6,200,000 2016
$6,200,000 2015 $6,200,000 2014 $6,200,000 2013 $6,200,000 2012 $6,200,000 2011 $6,175,000 $6,000,000 2009 $5,500,000 2008 $5,500,000 2007 $5,000,000 2006
$5,000,000 2005 $5,000,000 $4,600,000 Trophies ( edit ) The 1976 cup won by Van der Hum .
</item 14>

<item 15>
Melbourne Cup
Maree Lyndon became the first female to ride in the Melbourne Cup , when she partnered Argonaut Style in 1987 , in which she ran second last in the 21 horse
field . In 2004 , Makybe Diva became the first mare to win two cups , and also the first horse to win with different trainers , after David Hall moved to Hong
Kong and transferred her to the Lee Freedman stables . The 2005 Melbourne Cup was held before a crowd of 106,479 . Makybe Diva made history by becoming the only
horse to win the race three times . Trainer Lee Freedman said after the race , `` Go and find the youngest child on the course , because that 's the only person
here who will have a chance of seeing this happen again in their lifetime . '' Due to the 2007 Australian Equine influenza outbreak , believed to have been
started by a horse brought into Australia from Japan , neither Delta Blues nor Pop Rock participated in the 2007 Melbourne Cup . Both horses had been stabled in
Japan .
</item 15>

<item 16>
Melbourne Cup
Both horses had been stabled in Japan . Corowa , NSW trained `` Leica Falcon '' also was not be permitted to race in Victoria , despite Corowa being close to
the Victorian border . Leica Falcon was ordained as the new staying star of Australian racing in 2005 when he ran fourth in both the Caulfield Cup and in Makybe
Diva 's famous third Melbourne Cup victory . But serious leg injuries saw the horse not race for another 20 months . Efficient , the previous year 's VRC Derby
winner , won the race . In 2013 , Damien Oliver returned from an eight - month ban , after betting against his own mount at a previous race meet , to win his
3rd Melbourne cup . 180 degree panorama of the racecourse Timeline of Notable events ( edit ) 1861 - The very first Melbourne Cup was held with 17 runners . The
eventful race ( a horse bolted prior to the start and 3 horses fell during the race of which 2 had to be put down ) was won by Archer . 1862 - Archer became the
first horse to win the race twice .
</item 16>

<item 17>
Melbourne Cup
2003 -- The first Melbourne Cup Tour was conducted around Australia , and the biggest crowd , of 122,736 , is recorded at Flemington . 2005 -- Makybe Diva
became the only horse so far to win the Melbourne Cup three times . 2008 -- The `` Cup King '' , Bart Cummings , took his 12th win in the Melbourne Cup with
Viewed 2010 - 150th anniversary . Americain becomes the first French - trained horse to win the race , and Gerald Mosse the first French jockey . 2011 - French
based horse Dunaden wins from Red Cadeaux in the closest finish ever . 2012 - The first seven finishers in the race were bred in Ireland . 2013 - Trainer Gai
Waterhouse became the first Australian female trainer to train the winner of the race when Fiorente won . Her father , legendary trainer Tommy J. Smith was also
a Melbourne Cup Winning trainer ( Toparoa in 1955 and Just A Dash in 1981 ) . 2014 - Two horses die due to racing in the 2014 Melbourne Cup .
</item 17>

<item 18>
Melbourne Cup
Subsequent foreign bred horses to win Cup were Backwood 1924 ; Phar Lap 1930 ; Wotan 1936 Belldale Ball 1980 ; At Talaq 1986 ; Kingston Rule 1990 ; Vintage Crop
1993 ; Jeune 1994 ; Media Puzzle 2002 ; Makybe Diva 2003 , 2004 , 2005 ; Americain 2010 and Dunaden 2011 . The 1938 Melbourne Cup was won by trainer Mrs. Allan
McDonald , who conditioned Catalogue . Mrs McDonald was a successful trainer in New Zealand , however , at the time women were not allowed to compete as
trainers in Australia so her husband 's name was officially recorded as the winning trainer . The 2001 edition was won by New Zealand mare Ethereal , trained by
Sheila Laxon , the first woman to formally train a Melbourne Cup winner . She also won the Caulfield Cup , a 2,400 metre race also held in Melbourne , and
therefore has won the `` Cups Double '' .
</item 18>

<item 19>
Melbourne Cup
He carried 53 lb ( 24 kg ) more than second placed horse Highborn . 1894 -- Strand starts were introduced to Flemington . 1896 -- The Melbourne Cup was first
filmed . This race was won by Newhaven . 1915 -- First woman owner to win was Mrs E.A. Widdis with Patrobas . 1916 -- The race was postponed until the following
Saturday . 1925 -- The first radio broadcast of the Melbourne Cup was made by the Australian Broadcasting Company . 1930 - The legendary Phar Lap won his
Melbourne Cup ( after a 3rd placing the previous year ) , as the shortest priced favourite in history and the only favourite to win at ' odds on ' ( 8 / 11 ) .
1931 -- The first year the totalisator operated at the Melbourne Cup . The Totalisator Agency Board was introduced in 1961 . It was also the last of 3 Melbourne
Cups that Phar Lap contested , where the handicappers allotted him 10 st 10 lb ( 68 kg ) , the heaviest weight ever carried in the race . He only managed to
finish 8th behind White Nose .
</item 19>

<item 20>
The Melbourne Cup’s largest field was 39 runners in 1890. International entrants (except New Zealand horses) must complete at least 14 days’ pre-travel
quarantine at approved facilities; Werribee’s centre accommodates 24 horses. In 2017, prize money totalled A$6.2 million, plus trophies valued at $175,000; the
winner received $3.6 million, and the top 10 earned prize money. Earnings are split 85
</item 20>
=== END ITEM id=680f7165dad27c1a ===

=== ITEM id=89b4d679fde2c8b3 ===
Gold sentences and facts:
Sentence 0: The United States two - dollar bill ( $2 ) is a current denomination of U.S. currency . The third U.S. President ( 1801 -- 09 ) , Thomas Jefferson , is featured on the obverse of the note . The reverse features an engraving of the painting The Declaration of Independence by John Trumbull . Throughout the $2 bill 's pre-1929 life as a large - sized note , it was issued as a United States Note , National Bank Note , silver certificate , Treasury or `` Coin '' Note and Federal Reserve Bank Note . When U.S. currency was changed to its current size , the $2 bill was issued only as a United States Note . Production went on until 1966 , when the series was discontinued . Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design . Two - dollar bills are seldom seen in circulation as a result of banking policies with businesses which has resulted in low production numbers due to lack of demand . This comparative scarcity in circulation , coupled with a lack of public knowledge that the bill is still in production and circulation , has also inspired urban legends and occasionally has created problems for people trying to use the bill to make purchases .
  Fact 0.0: The United States two-dollar bill ($2) is a current denomination of U.S. currency.
  Fact 0.1: Thomas Jefferson was the third U.S. President.
  Fact 0.2: Thomas Jefferson served as President from 1801 to 1809.
  Fact 0.3: Thomas Jefferson is featured on the obverse of the $2 bill.
  Fact 0.4: The reverse of the $2 bill features an engraving of the painting The Declaration of Independence by John Trumbull.
  Fact 0.5: Before 1929, the $2 bill was a large-sized note.
  Fact 0.6: Before 1929, the $2 bill was issued as a United States Note.
  Fact 0.7: Before 1929, the $2 bill was issued as a National Bank Note.
  Fact 0.8: Before 1929, the $2 bill was issued as a silver certificate.
  Fact 0.9: Before 1929, the $2 bill was issued as a Treasury or "Coin" Note.
  Fact 0.10: Before 1929, the $2 bill was issued as a Federal Reserve Bank Note.
  Fact 0.11: When U.S. currency was changed to its current size, the $2 bill was issued only as a United States Note.
  Fact 0.12: Production of the $2 bill went on until 1966, when the series was discontinued.
  Fact 0.13: Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design.
  Fact 0.14: Two-dollar bills are seldom seen in circulation as a result of banking policies with businesses.
  Fact 0.15: The banking policies with businesses resulted in low production numbers due to lack of demand.
  Fact 0.16: The comparative scarcity of $2 bills in circulation, coupled with a lack of public knowledge that the bill is still in production and circulation, has inspired urban legends.
  Fact 0.17: The comparative scarcity of $2 bills and the lack of public knowledge about them have occasionally created problems for people trying to use the bill to make purchases.

Retrieved items:
<item 1>
United States two-dollar bill
Reason.com . Retrieved June 15 , 2017 . Jump up ^ `` Lunchroom Lunacy : ISD cops investigate $2 bill spent on school lunch '' . abc13.com . Retrieved Feb 27 ,
2018 . Jump up ^ `` Series 1995 $2 '' . USpapermoney.info . Retrieved February 9 , 2011 . Jump up ^ `` Series 2003 $2 '' . USpapermoney.info . Retrieved
February 9 , 2011 . Jump up ^ `` BEP to Raise Uncut Currency Sheet Prices '' . coinnews.net . Retrieved July 21 , 2012 . Jump up ^ `` Large Size. 1896 . Silver
Certificates . Bound Presentation Set of the First Educational Uncut Sheets. $1 , $2 , and $5 . Fr - 224 , 247 , and 268 . PMG Photo Proof Certificates '' .
stacksbowers.com . Retrieved July 21 , 2012 . Jump up ^ `` Woz and the Secret Service : `` The infamous $2 bill incident '' `` .
</item 1>

<item 2>
United States two-dollar bill
Each note was an obligation of the issuing Federal Reserve Bank and could only be redeemed at the corresponding bank . The obverse of the note featured a
borderless portrait of Thomas Jefferson to left and wording in the entire center . The reverse featured a World War I battleship . Beginning in the 1950s ,
production of $2 bills began to decrease . The relative scarcity of the bills lead some to start saving any they found , with the inevitable result that the
notes became rarer in circulation . Currently , the circulation of $2 bills accounts for around 1 % of the U.S. currency in circulation . Small size notes (
edit ) ( 6.14 × 2.61 in ≅ 156 × 66 mm ) 1928 -- 1966 ( edit ) In 1928 , when all U.S. currency was changed to its current size , the $2 bill was issued only as
a United States Note . The obverse featured a cropped version of Thomas Jefferson 's portrait that had been on previous $2 bills . The reverse featured
Jefferson 's home , Monticello . The note 's seal and serial numbers were red .
</item 2>

<item 3>
United States two-dollar bill
In 1976 production of the two - dollar denomination was resumed and the two - dollar bill was finally assigned as a Federal Reserve Note , with a new reverse
design featuring John Trumbull 's depiction of the drafting of the United States Declaration of Independence replacing the previous design of Monticello . It
has remained a current denomination since then . It was estimated that if the two - dollar bill replaced approximately half of the one - dollar bills in
circulation , the federal government would be able to save about $26 million in 1976 dollars ( $112 million adjusted for inflation ) over the period from 1976
to 1981 , due to reduced production , storage , and shipping costs . However , due to their limited use , two - dollar bills are not printed as frequently in a
new series like other denominations , which are produced according to demand . Though some cash registers accommodate the bill , its slot is often used for
things like checks and rolls of coins . Some bill acceptors found in vending machines , self checkout lanes , and other automated kiosks are configured to
accommodate two - dollar bills , even if the fact is not stated on the label .
</item 3>

<item 4>
United States two-dollar bill
Federal Reserve Bank of Minneapolis . Retrieved January 2 , 2018 . Jump up ^ Stone , Suzanne J. ( March -- April 1976 ) . `` The $2 Bill Returns '' ( PDF ) .
The Economic Review . Federal Reserve Bank of Richmond . 62 ( 2 ) . Retrieved December 21 , 2014 . Jump up ^ `` $2.00 still printed ? '' . Ustreas.gov .
Archived from the original on July 25 , 2010 . Retrieved July 27 , 2010 . Jump up ^ `` $2 accepting vending machines '' . 4mega-vending.com . Retrieved February
9 , 2011 . Jump up ^ `` Use The $2 '' . Retrieved October 30 , 2008 . ^ Jump up to : `` Series 2003A $2 '' . USpapermoney.info . Retrieved February 9 , 2011 .
Jump up ^ `` FAQs : Denominations of currency '' . United States Department of the Treasury . Archived from the original on August 25 , 2014 .
</item 4>

<item 5>
United States two-dollar bill
When U.S. currency was changed to its current size , the $2 bill was issued only as a United States Note . Production went on until 1966 , when the series was
discontinued . Ten years passed before the $2 bill was reissued as a Federal Reserve Note with a new reverse design . Two - dollar bills are seldom seen in
circulation as a result of banking policies with businesses which has resulted in low production numbers due to lack of demand . This comparative scarcity in
circulation , coupled with a lack of public knowledge that the bill is still in production and circulation , has also inspired urban legends and occasionally
has created problems for people trying to use the bill to make purchases . Contents ( hide ) 1 Denomination overview 2 Rarity 3 History 3.1 Large - sized notes
3.2 Small size notes 3.2. 1 1928 -- 1966 3.2. 2 1976 -- present 3.3 Series dates 3.3. 1 Large size 3.3.
</item 5>

<item 6>
United States two-dollar bill
In response , the Treasury stated : `` The $2 bill remains one of our circulating currency denominations ... As of April 30 , 2007 there were $1,549,052,714
worth of $2 bills in circulation worldwide . '' Things such as unusual serial numbers ( example : A11111111A ) , and replacement notes designated by a star in
the serial number can raise the collector value . `` Collectible '' two - dollar bills have been made and sold by coin dealers and others in recent years merely
by adding colors and special graphics to regular issue bills by using computer printers . However , these bills are not authorized by the Bureau of Engraving
and Printing ( BEP ) and are not worth anything more than face value on the collectors ' market . Certain conventions and tourism / convention bureaus
capitalize on the scarcity of $2 bills in circulation , encouraging convention attendees and tourists to spend $2 bills in order to illustrate to the host
communities the economic impact that the conventions and tourism bring . Sometimes known as `` SpendTom '' campaigns , the $2 bills linger in the community as a
constant reminder . Some campaigns encourage people to participate in a hunt for the bills in order to win prizes .
</item 6>

<item 7>
United States two-dollar bill
Visual snapshot ( edit ) A chronological display of the American two - dollar bill . Visual collection of the two - dollar bill throughout the history of the
United States . Usage ( edit ) Over five million $2 bills are entered into the database of the American currency - tracking website Where 's George ? . Because
$2 bills are uncommon in daily use , their use can make a particular group of spenders visible . A documented case of using two - dollar bills to send a message
to a community is the case of Geneva Steel and the communities in surrounding Utah County . In 1989 , Geneva Steel paid its employee bonuses in $2 bills . When
the bills began to appear in different places , people recognized the importance of the company to the local economy . Use of the two - dollar bill is also
being suggested by some gun rights activists to show support for Second Amendment rights , particularly at stores that allow Open Carry or Concealed carry of
weapons on their premises . Two - dollar notes have also seen increased usage in situations where tipping is encouraged , especially in strip clubs .
</item 7>

<item 8>
United States two-dollar bill
Some campaigns encourage people to participate in a hunt for the bills in order to win prizes . History ( edit ) Large - sized notes ( edit ) First $2 bill
issued in 1862 as a Legal Tender Note . Series 1886 $2 Silver Certificate depicting Winfield Scott Hancock Series 1890 featuring James McPherson . This `` Coin
Note '' was used for government purchases of silver bullion from the mining industry . ( approximately 7.4218 × 3.125 in ≅ 189 × 79 mm ) In March 1862 , the
first $2 bill was issued as a Legal Tender Note ( United States Note ) with a portrait of Alexander Hamilton ; the portrait of Hamilton used was a profile view
and is not the same portrait used currently for the $10 bill . The continental congress based on defending the United States , released on June 25 , 1776 ,
began to authorize $2 credit , the circulation of 49,000 copies . Pass two - dollar bill was first used in March 1862 . Between 1966 and 1976 , two - dollar
notes were not printed .
</item 8>

<item 9>
United States two-dollar bill
Military Times . Retrieved February 15 , 2012 . Jump up ^ `` Starbucks `` $2 for 2A '' Appreciation Day Going Viral `` . The Truth About Guns . Retrieved
February 15 , 2012 . Jump up ^ `` $2 bill increasing in use and shedding its ' play - money ' image '' . USA Today . November 7 , 2006 . Retrieved February 17 ,
2011 . Jump up ^ `` Clemson University Traditions '' . Retrieved October 3 , 2016 . Jump up ^ Phillips , Michael M. `` What 's The Most Useful Form of Cash ? (
Hint : It 's not a $100 Bill ) '' ) The Wall Street Journal. February 23 , 2018 . Jump up ^ `` Man arrested , cuffed after using $2 bills '' . WND.com .
Retrieved June 15 , 2017 . Jump up ^ `` Little Girl Detained By Police After Trying to Buy School Lunch with Real $2 Bill '' . Reason.com . Retrieved June 15 ,
2017 .
</item 9>

<item 10>
United States two-dollar bill
Archived from the original on August 25 , 2014 . Retrieved August 25 , 2014 . Jump up ^ bbbconsumeralert ( January 27 , 2010 ) . `` Sometimes a $2 Bill is Just
a $2 Bill '' . Tucson Citizen.com . Retrieved February 9 , 2011 . Jump up ^ `` Spend Tom 2010 '' . Visit California . January 1 , 2010 . Retrieved February 17 ,
2014 . Jump up ^ Arthur L. Friedberg , Ira S. Friedberg , David L. ( INT ) Ganz ( 2005 ) . A Guide Book of United States Paper Money . Whitman Publishing , LLC
. pp. 88 -- 90 . ISBN 0 - 7948 - 1786 - 6 . Retrieved February 9 , 2011 . CS1 maint : Uses authors parameter ( link ) Jump up ^ Arthur L. Friedberg , Ira S.
Friedberg , David L. ( INT ) Ganz ( 2005 ) .
</item 10>

<item 11>
United States two-dollar bill
The note 's seal and serial numbers were red . The Series of 1928 $2 bill featured the treasury seal superimposed by the United States Note obligation to the
left and a large gray TWO to the right . In 1953 the $2 bill received minor design changes analogous to the $5 United States Note . The treasury seal was made
smaller and moved to the right side of the bill ; it was superimposed over the gray word TWO . The United States Note obligation now became superimposed over a
gray numeral 2 . The reverse remained unchanged . The final change to $2 United States Notes came in 1963 when the motto IN GOD WE TRUST was added to the
reverse over the Monticello . And , because dollar bills were soon to no longer be redeemable in silver , WILL PAY TO THE BEARER ON DEMAND was removed from the
obverse . Two - dollar bills , along with $5 and $100 United States Notes , were officially discontinued in August 1966 , although they remain legal tender .
1976 -- present ( edit ) Series 1976 first day of issue $2 bill with a canceled JFK postage stamp .
</item 11>

<item 12>
United States two-dollar bill
Uncut sheets of Series 2003A have also been produced , although in this case circulating currency for all districts has also been made . All two - dollar bills
beginning with Series 1995 have been printed in the BEP facility in Fort Worth , Texas ( indicated by `` FW '' preceding the face plate number on the obverse of
the note ) . Uncut sheets of $2 bills are available in various sizes . A 32 - subject sheet , which is the original - size sheet on which the notes are printed
, is available . Other sheet sizes available have been cut from the original 32 - subject sheet . These include half ( 16 - note ) , quarter ( 8 - note ) , and
eighth ( 4 - note ) sheets for $2 bills . Uncut sheets are sold for more than their respective face values . Uncut sheets of large size notes ( issued before
1928 ) also exist , but are extremely rare . Steve Wozniak , a co-founder of Apple Inc.
</item 12>

<item 13>
United States two-dollar bill
If the bills were stamped in an exotic place , the value may be slightly higher . However , no first - day - issued 1976 $2 bills with stamps are especially
rare or valuable . Despite their age , crisp , uncirculated series 1976 $2 bills are not uncommon and are not particularly valuable . These notes were saved and
hoarded upon their original issue and are plentiful today . A typical single uncirculated 1976 $2 bill is worth only slightly above face value . If the note is
circulated , then it is only worth its $2 face value . In 1996 and 1997 , 153,600,000 bills were printed as Series 1995 for the Federal Reserve District of
Atlanta . In 2004 , 121,600,000 of the Series 2003 bills were printed for the Minneapolis Federal Reserve Bank . An issue of Series 2003A $2 bills was printed
from July to September 2006 for all twelve Federal Reserve Banks . In all , 220,800,000 notes were printed . In February 2012 , the B.E.P.
</item 13>

<item 14>
United States two-dollar bill
Although they are generally available at most banks , two - dollar bills are usually not handed out arbitrarily except upon specific request by the customer ,
and even then , may cause a delay with a trip to the vault . Rarity ( edit ) The seeming rarity of a $2 bill can be attributed to its low printing numbers as a
Federal Reserve Note . Hoarding of the series due to lack of public knowledge of the $2 bill has resulted in very few bills seen in circulation . After its
initial release , supplies of the Series 1976 two - dollar bill were allowed to dwindle until August 1996 when a new series dated 1995 began to be printed .
This series was only printed for the Federal Reserve Bank of Atlanta . Today , there is a common misconception by the general public that the $2 bill is no
longer being produced . According to the Treasury , it `` receives many letters asking why the $2 bill is no longer in circulation '' .
</item 14>

<item 15>
Large denominations of United States currency
See history of the United States dollar . Passive retirement ( edit ) Although they are still legal tender in the United States , high - denomination bills were
last printed on December 27 , 1945 , and officially discontinued on July 14 , 1969 , by the Federal Reserve System , due to ' lack of use ' . The $5,000 and
$10,000 effectively disappeared well before then . The Federal Reserve began taking high - denomination currency out of circulation ( destroying large bills
received by banks ) in 1969 . As of May 30 , 2009 , only 336 $10,000 bills were known to exist ; 342 remaining $5,000 bills ; and 165,372 remaining $1,000 bills
. Due to their rarity , collectors often pay considerably more than the face value of the bills to acquire them . Some are in museums in other parts of the
world . For the most part , these bills were used by banks and the Federal government for large financial transactions . This was especially true for gold
certificates from 1865 to 1934 .
</item 15>

<item 16>
United States two-dollar bill
On April 13 , 1976 , the Treasury Department reintroduced the $2 bill as a cost - saving measure . Series 1976 $2 bills were redesigned and issued as a Federal
Reserve Note . The obverse design remains basically unchanged since 1928 and features the same portrait of Jefferson . A green treasury seal and serial numbers
replace the red used on the previous United States Notes . Since the reissue of the bill coincided with the United States Bicentennial , it was decided to use a
bicentennial themed design on the reverse . An engraved rendition ( not an exact reproduction ) of John Trumbull 's The Declaration of Independence replaced
Monticello on the reverse . First day issues of the new $2 bills could be taken to a post office and stamped with the date `` APR 13 1976 '' . In all ,
590,720,000 notes from Series 1976 were printed . Currently , stamped series 1976 $2 bills typically trade for about twice their face value . If the bills were
stamped in an exotic place , the value may be slightly higher .
</item 16>

<item 17>
United States two-dollar bill
Between 1966 and 1976 , two - dollar notes were not printed . By 1869 , the $2 United States Note was redesigned with the now familiar portrait of Thomas
Jefferson to the left and a vignette of the United States Capitol in the center of the obverse . This note also featured green tinting on the top and left side
of the obverse . Although this note is technically a United States Note , TREASURY NOTE appeared on it instead of UNITED STATES NOTE . The reverse was
completely redesigned . This series was again revised in 1874 , changes on the obverse included removing the green tinting , adding a red floral design around
WASHINGTON D.C. , and changing the term TREASURY NOTE to UNITED STATES NOTE . The 1874 design was also issued as Series of 1875 and 1878 and by 1880 the red
floral design around WASHINGTON D.C. on the United States Note was removed and the serial numbers were changed to blue . This note with the red floral design
was also issued as Series of 1917 but with red serial numbers by that time .
</item 17>

<item 18>
United States two-dollar bill
In February 2012 , the B.E.P. printed 512,000 Series 2009 $2 Star Notes , in anticipation of more regular runs being printed later in 2012 . Series 2009 $2
bills were issued to banks during the summer of 2012 . In November 2013 , the B.E.P. began printing series 2013 $2 bills for the Federal Reserve Bank of Atlanta
; these notes entered circulation in early 2014 . A total of 44,800,000 notes were ordered for fiscal year 2014 , which ran from October 2013 through September
2014 . Series dates ( edit ) Large size ( edit ) Series 1880 $2 Legal Tender note showing a large brown treasury seal . The signatures of Blanche Bruce & A.U.
Wyman . are present on the obverse near the bottom Type Series Register Treasurer Seal Notes Legal Tender Note 1862 Lucius E. Chittenden F.E. Spinner Small Red
w / rays Also called a `` Greenback '' . Legal Tender Note 1869 John Allison F.E.
</item 18>

<item 19>
United States two-dollar bill
Retrieved February 9 , 2011 . CS1 maint : Uses authors parameter ( link ) Jump up ^ Stone , Suzanne J. ( March -- April 1976 ) . `` The $2 Bill Returns '' .
Retrieved February 9 , 2011 . Jump up ^ Bureau of Engraving and Printing . `` Annual Production Figures '' . Archived from the original on March 4 , 2007 .
Retrieved April 14 , 2007 . Jump up ^ `` Series 2009 $2 '' . USpapermoney.info . Retrieved April 29 , 2012 . Jump up ^ `` 2012 BEP Production Info via FOIA '' .
WheresGeorge.com . Retrieved April 29 , 2012 . Jump up ^ `` Series 2013 $2 '' . USpapermoney.info . Retrieved February 19 , 2014 . Jump up ^ `` 1869 $2 Legal
Tender Rainbow Note '' . usrarecurrency.com . Retrieved November 14 , 2015 . Jump up ^ Kathy Lawrence ( May 19 , 2011 ) .
</item 19>

<item 20>
United States two-dollar bill
1 Large size 3.3. 2 Small size 4 Visual snapshot 5 Usage 5.1 Lockheed U-2 5.2 Incidents 6 Uncut currency sheets 7 References 8 External links Denomination
overview ( edit ) The denomination of two dollars was authorized under a congressional act , and first used in March 1862 . The denomination was continuously
used until the 1960s ; by this time the United States Note was the only remaining class of U.S. currency the two - dollar bill was assigned to . In 1966 it was
decided to discontinue all United States Notes from production , which included the two - dollar bill . The two - dollar bill initially was not reassigned to
the Federal Reserve Note class of United States currency and was thus fully discontinued ; the Treasury Department cited the two - dollar bill 's low use and
unpopularity as the reason for not immediately resuming use of the denomination .
</item 20>
=== END ITEM id=89b4d679fde2c8b3 ===

=== ITEM id=8d6cba2f58512ee0 ===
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
ATP synthase
`` Partial resolution of the enzymes catalyzing oxidative phosphorylation. 8 . Properties of a factor conferring oligomycin sensitivity on mitochondrial
adenosine triphosphatase '' . The Journal of Biological Chemistry . 241 ( 10 ) : 2461 -- 6 . PMID 4223640 . Jump up ^ Mccarty RE ( November 1992 ) . `` A plant
biochemist 's view of H + - ATPases and ATP synthases `` . The Journal of Experimental Biology . 172 ( Pt 1 ) : 431 -- 441 . PMID 9874753 . Jump up ^ PDB : 5ARA
​ ; Zhou A , Rohou A , Schep DG , Bason JV , Montgomery MG , Walker JE , Grigorieff N , Rubinstein JL ( October 2015 ) . `` Structure and conformational states
of the bovine mitochondrial ATP synthase by cryo - EM '' . eLife. 4 : e10180 . doi : 10.7554 / eLife. 10180 . PMC 4718723 . PMID 26439008 .
</item 2>

<item 3>
Graph query row:
entity: regulatory site
relationship: RELATED_TO
related: active site
</item 3>

<item 4>
ATP synthase
Nature Structural Biology . 7 ( 11 ) : 1055 -- 61 . doi : 10.1038 / 80981 . PMID 11062563 . Jump up ^ Menz RI , Walker JE , Leslie AG ( August 2001 ) . ``
Structure of bovine mitochondrial F ( 1 ) - ATPase with nucleotide bound to all three catalytic sites : implications for the mechanism of rotary catalysis '' .
Cell. 106 ( 3 ) : 331 -- 41 . PMID 11509182 . Further reading ( edit ) Nick Lane : The Vital Question - Energy , Evolution , and the Origins of Complex Life ,
Ww Norton , 2015 - 07 - 20 , ISBN 978 - 0393088816 ( Link points to Figure 10 showing model of ATP synthase ) External links ( edit ) Boris A. Feniouk : `` ATP
synthase -- a splendid molecular machine '' Well illustrated ATP synthase lecture by Antony Crofts of the University of Illinois at Urbana - Champaign .
</item 4>

<item 5>
ATP synthase
`` Atomic model for the dimeric FO region of mitochondrial ATP synthase '' . Science . 358 ( 6365 ) : 936 -- 40 . doi : 10.1126 / science. aao4815 . PMID
29074581 . Jump up ^ Gresser MJ , Myers JA , Boyer PD ( October 1982 ) . `` Catalytic site cooperativity of beef heart mitochondrial F adenosine triphosphatase
. Correlations of initial velocity , bound intermediate , and oxygen exchange measurements with an alternating three - site model '' . The Journal of Biological
Chemistry . 257 ( 20 ) : 12030 -- 8 . PMID 6214554 . Jump up ^ Nakamoto RK , Baylis Scanlon JA , Al - Shawi MK ( August 2008 ) . `` The rotary mechanism of the
ATP synthase '' . Archives of Biochemistry and Biophysics. 476 ( 1 ) : 43 -- 50 . doi : 10.1016 / j. abb. 2008.05. 004 . PMC 2581510 .
</item 5>

<item 6>
Graph query row:
entity: regulatory site
relationship: RELATED_TO
related: modulator molecule
</item 6>

<item 7>
ATP synthase
A. 2 ) H ( F - type ) H transporting , mitochondrial : ATP5A1 ATP5B ATP5C1 ATP5C2 ATP5D ATP5E ATP5F1 ATP5G1 ATP5G2 ATP5G3 ATP5H ATP5I ATP5J ATP5J2 ATP5L ATP5L2
ATP5O ATP5S H ( V - type ) H transporting , lysosomal : ATP6AP1 ATP6AP2 ATP6V1A ATP6V1B1 ATP6V1B2 ATP6V1C1 ATP6V1C2 ATP6V1D ATP6V1E1 ATP6V1E2 ATP6V1F ATP6V1G1
ATP6V1G2 ATP6V1G3 ATP6V1H ATP6V0A1 ATP6V0A2 ATP6V0A4 ATP6V0B ATP6V0C ATP6V0D1 ATP6V0D2 ATP6V0E ATP6V0E1 TCIRG1 A-ATPase found in Archea P - type ATPase ( 3. A.
</item 7>

<item 8>
ATP synthase
Simplified model of F F - ATPase alias ATP synthase of E. coli . Subunits of the enzyme are labeled accordingly . Rotation engine of ATP synthase . Located
within the thylakoid membrane and the inner mitochondrial membrane , ATP synthase consists of two regions F and F. F causes rotation of F and is made of c -
ring and subunits a , b , d , F6. F is made of α , β , γ , δ ( \ displaystyle \ alpha , \ beta , \ gamma , \ delta ) subunits . F has a water soluble par that
can hydrolyze ATP . F on the other hand has mainly hydrophobic regions . F F creates a pathway for protons movement across the membrane . F region ( edit ) The
F portion of ATP synthase is hydrophilic and responsible for hydrolyzing ATP . Subunits α ( \ displaystyle \ alpha ) and β ( \ displaystyle \ beta ) make a
hexamer with 6 binding sites . Three of them are catalytically inactive and they bind ADP . Other three subunits catalyze the ATP synthesis .
</item 8>

<item 9>
ATP synthase
5.5 - 6 : Polymerization motors Dynamin Tubulin Enzymes Activity Active site Binding site Catalytic triad Oxyanion hole Enzyme promiscuity Catalytically perfect
enzyme Coenzyme Cofactor Enzyme catalysis Regulation Allosteric regulation Cooperativity Enzyme inhibitor Classification EC number Enzyme superfamily Enzyme
family List of enzymes Kinetics Enzyme kinetics Eadie -- Hofstee diagram Hanes -- Woolf plot Lineweaver -- Burk plot Michaelis -- Menten kinetics Types EC1
Oxidoreductases ( list ) EC2 Transferases ( list ) EC3 Hydrolases ( list ) EC4 Lyases ( list ) EC5 Isomerases ( list ) EC6 Ligases ( list ) Molecular and
Cellular Biology portal Retrieved from `` https://en.wikipedia.org/w/index.php?title=ATP_synthase&oldid=821081799 '' Categories : Enzymes Cellular respiration
Photosynthesis EC 3.6.
</item 9>

<item 10>
Regulatory site
This biochemistry article is a stub . You can help Wikipedia by expanding it . Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Regulatory_site&oldid=807494796 '' Categories : Protein structure Biochemistry stubs Hidden categories : Articles to
be merged from October 2017 All articles to be merged Articles lacking sources from December 2009 All articles lacking sources All stub articles Talk About
Wikipedia Add links This page was last edited on 28 October 2017 , at 09 : 38 . About Wikipedia
</item 10>

<item 11>
ATP synthase
type 8 : ATP8A1 ATP8B1 ATP8B2 ATP8B3 ATP8B4 Class II , type 9 : ATP9A ATP9B Class V , type 10 : ATP10A ATP10B ATP10D Class VI , type 11 : ATP11A ATP11B ATP11C
type 13 : ATP13A1 ATP13A2 ATP13A3 ATP13A4 ATP13A5 see also ATPase disorders Mitochondrial proteins Outer membrane fatty acid degradation Carnitine
palmitoyltransferase I Long - chain - fatty - acid -- CoA ligase tryptophan metabolism Kynureninase monoamine neurotransmitter metabolism Monoamine oxidase
Intermembrane space Adenylate kinase Creatine kinase Inner membrane oxidative phosphorylation Coenzyme Q -- cytochrome c reductase Cytochrome c NADH
dehydrogenase Succinate dehydrogenase pyrimidine metabolism Dihydroorotate dehydrogenase mitochondrial shuttle Malate - aspartate shuttle Glycerol phosphate
shuttle other Glutamate aspartate transporter Glycerol - 3 - phosphate dehydrogenase ATP synthase Carnitine
</item 11>

<item 12>
Regulatory site
Regulatory site - Wikipedia Regulatory site Jump to : navigation , search It has been suggested that this article be merged with Allosteric regulation . (
Discuss ) Proposed since October 2017 . This article does not cite any sources . Please help improve this article by adding citations to reliable sources .
Unsourced material may be challenged and removed . ( December 2009 ) ( Learn how and when to remove this template message ) A regulatory site ( also known as an
`` allosteric site '' ) is a site on an allosteric protein to which a modulator molecule ( or allosteric regulator ) binds . This ligand - binding site on a
receptor or enzyme is distinct from the active site . Allosteric modulators alter enzyme activity by binding to the regulatory site . Some allosteric regulators
activate enzymes , while others inhibit them . The working hypothesis is that when allosteric regulators bind to the regulatory site , the protein undergoes
conformational changes which changes the enzyme 's activity . This biochemistry article is a stub . You can help Wikipedia by expanding it .
</item 12>

<item 13>
ATP synthase
Because of its rotating subunit ATP Synthase is a molecular machine . Contents ( hide ) 1 Nomenclature 2 Structure and function 2.1 F region 2.2 F region 3
Binding model 4 Physiological role 5 Evolution 6 In different species 6.1 E. coli 6.2 Yeast 6.3 Plant 6.4 Bovine 6.5 Human 7 See also 8 References 9 Further
reading 10 External links Nomenclature ( edit ) The F fraction derives its name from the term `` Fraction 1 '' and F ( written as a subscript letter `` o '' ,
not `` zero '' ) derives its name from being the binding fraction for oligomycin , a type of naturally - derived antibiotic that is able to inhibit the F unit
of ATP synthase . These functional regions consist of different protein subunits -- refer to tables . Structure and function ( edit ) Bovine mitochondrial ATP
synthase . The F , F , axle , and stator regions are color coded magenta , green , orange , and cyan respectively . Simplified model of F F - ATPase alias ATP
synthase of E. coli .
</item 13>

<item 14>
ATP synthase
According to the current model of ATP synthesis ( known as the alternating catalytic model ) , the transmembrane potential created by ( H+ ) proton cations
supplied by the electron transport chain , drives the ( H+ ) proton cations from the intermembrane space through the membrane via the F region of ATP synthase .
A portion of the F ( the ring of c - subunits ) rotates as the protons pass through the membrane . The c - ring is tightly attached to the asymmetric central
stalk ( consisting primarily of the gamma subunit ) , causing it to rotate within the alpha beta of F causing the 3 catalytic nucleotide binding sites to go
through a series of conformational changes that leads to ATP synthesis . The major F subunits are prevented from rotating in sympathy with the central stalk
rotor by a peripheral stalk that joins the alpha beta to the non-rotating portion of F. The structure of the intact ATP synthase is currently known at low -
resolution from electron cryo - microscopy ( cryo - EM ) studies of the complex .
</item 14>

<item 15>
Graph query row:
entity: regulatory site
relationship: LOCATED_IN
related: enzyme
</item 15>

<item 16>
ATP synthase
ATP synthase - wikipedia ATP synthase Jump to : navigation , search ATP Synthase Molecular model of ATP synthase determined by X-ray crystallography . Stator is
not shown here . Identifiers EC number 3.6. 3.14 CAS number 9000 - 83 - 3 Databases IntEnz IntEnz view BRENDA BRENDA entry ExPASy NiceZyme view KEGG KEGG entry
MetaCyc metabolic pathway PRIAM profile PDB structures RCSB PDB PDBe PDBsum Gene Ontology AmiGO / QuickGO ( show ) Search PMC articles PubMed articles NCBI
proteins ATP synthase is an enzyme that creates the energy storage molecule adenosine triphosphate ( ATP ) . ATP is the most commonly used `` energy currency ''
of cells for most organisms . It is formed from adenosine diphosphate ( ADP ) and inorganic phosphate ( P ) .
</item 16>

<item 17>
ATP synthase
The cryo - EM model of ATP synthase suggests that the peripheral stalk is a flexible structure that wraps around the complex as it joins F to F. Under the right
conditions , the enzyme reaction can also be carried out in reverse , with ATP hydrolysis driving proton pumping across the membrane . The binding change
mechanism involves the active site of a β subunit 's cycling between three states . In the `` loose '' state , ADP and phosphate enter the active site ; in the
adjacent diagram , this is shown in pink . The enzyme then undergoes a change in shape and forces these molecules together , with the active site in the
resulting `` tight '' state ( shown in red ) binding the newly produced ATP molecule with very high affinity . Finally , the active site cycles back to the open
state ( orange ) , releasing ATP and binding more ADP and phosphate , ready for the next cycle of ATP production . Physiological role ( edit ) Like other
enzymes , the activity of F F ATP synthase is reversible .
</item 17>

<item 18>
ATP synthase
Jump up ^ Ahmad Z , Okafor F , Laughlin TF . `` Role of Charged Residues in the Catalytic Sites of Escherichia coli ATP Synthase '' . Journal of Amino Acids.
2011 : 785741 . doi : 10.4061 / 2011 / 785741 . PMID 22312470 . Jump up ^ Devenish RJ , Prescott M , Roucou X , Nagley P ( May 2000 ) . `` Insights into ATP
synthase assembly and function through the molecular genetic manipulation of subunits of the yeast mitochondrial enzyme complex '' . Biochimica et Biophysica
Acta. 1458 ( 2 -- 3 ) : 428 -- 42 . doi : 10.1016 / S0005 - 2728 ( 00 ) 00092 - X . PMID 10838056 . Jump up ^ Kabaleeswaran V , Puri N , Walker JE , Leslie AG ,
Mueller DM ( November 2006 ) . `` Novel features of the rotary catalytic mechanism revealed in the structure of yeast F ATPase '' .
</item 18>

<item 19>
ATP synthase
Proton and Sodium translocating F - type , V - type and A-type ATPases in OPM database The Nobel Prize in Chemistry 1997 to Paul D. Boyer and John E. Walker for
the enzymatic mechanism of synthesis of ATP ; and to Jens C. Skou , for discovery of an ion - transporting enzyme , Na + , K + - ATPase . Harvard Multimedia
Production Site -- Videos -- ATP synthesis animation David Goodsell : `` ATP Synthase - Molecule of the Month '' Membrane transport protein : ion pumps ,
ATPases / ATP synthase ( TC 3A2 - 3A3 ) F - , V - , and A-type ATPase ( 3. A.
</item 19>

<item 20>
ATP synthase
The EMBO Journal . 25 ( 22 ) : 5433 -- 42 . doi : 10.1038 / sj. emboj. 7601410 . PMID 17082766 . Jump up ^ Stock D , Leslie AG , Walker JE ( November 1999 ) .
`` Molecular architecture of the rotary motor in ATP synthase '' . Science . 286 ( 5445 ) : 1700 -- 5 . PMID 10576729 . Jump up ^ Abrahams JP , Leslie AG ,
Lutter R , Walker JE ( August 1994 ) . `` Structure at 2.8 A resolution of F1 - ATPase from bovine heart mitochondria '' . Nature . 370 ( 6491 ) : 621 -- 8 .
doi : 10.1038 / 370621a0 . PMID 8065448 . Jump up ^ Gibbons C , Montgomery MG , Leslie AG , Walker JE ( November 2000 ) . `` The structure of the central stalk
in bovine F ( 1 ) - ATPase at 2.4 A resolution '' .
</item 20>
=== END ITEM id=8d6cba2f58512ee0 ===

=== ITEM id=4f5de9c200505e3a ===
Gold sentences and facts:
Sentence 0: Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O ( l ) + heat ΔG = − 2880 kJ per mol of C H O
  Fact 0.0: The simplified reaction is C H O (s) + 6 O (g) → 6 CO (g) + 6 H O (l) + heat.
  Fact 0.1: The free energy change ΔG is −2880 kJ per mol of C H O.

Retrieved items:
<item 1>
Cellular respiration
The products of this process are carbon dioxide and water , but the energy transferred is used to break bonds in ADP as the third phosphate group is added to
form ATP ( adenosine triphosphate ) , by substrate - level phosphorylation , NADH and FADH Simplified reaction : C H O ( s ) + 6 O ( g ) → 6 CO ( g ) + 6 H O (
l ) + heat ΔG = − 2880 kJ per mol of C H O The negative ΔG indicates that the reaction can occur spontaneously . The potential of NADH and FADH is converted to
more ATP through an electron transport chain with oxygen as the `` terminal electron acceptor '' . Most of the ATP produced by aerobic cellular respiration is
made by oxidative phosphorylation . This works by the energy released in the consumption of pyruvate being used to create a chemiosmotic potential by pumping
protons across a membrane . This potential is then used to drive ATP synthase and produce ATP from ADP and a phosphate group .
</item 1>

<item 2>
Cellular respiration
5 ATP ( if glycerol phosphate shuttle transfers hydrogen atoms ) or 2 × 2.5 ATP ( malate - aspartate shuttle ) 2 NADH + H from the oxidative decarboxylation of
pyruvate and 6 from Krebs cycle : 8 × 2.5 ATP 2 FADH from the Krebs cycle : 2 × 1.5 ATP Altogether this gives 4 + 3 ( or 5 ) + 20 + 3 = 30 ( or 32 ) ATP per
molecule of glucose The total ATP yield in ethanol or lactic acid fermentation is only 2 molecules coming from glycolysis , because pyruvate is not transferred
to the mitochondrion and finally oxidized to the carbon dioxide ( CO ) , but reduced to ethanol or lactic acid in the cytoplasm . Fermentation Main article :
Fermentation Without oxygen , pyruvate ( pyruvic acid ) is not metabolized by cellular respiration but undergoes a process of fermentation .
</item 2>

<item 3>
Cellular respiration
However , if oxygen is not present , fermentation of the pyruvate molecule will occur . In the presence of oxygen , when acetyl - CoA is produced , the molecule
then enters the citric acid cycle ( Krebs cycle ) inside the mitochondrial matrix , and is oxidized to CO while at the same time reducing NAD to NADH . NADH can
be used by the electron transport chain to create further ATP as part of oxidative phosphorylation . To fully oxidize the equivalent of one glucose molecule ,
two acetyl - CoA must be metabolized by the Krebs cycle . Two waste products , H O and CO , are created during this cycle . The citric acid cycle is an 8 - step
process involving 18 different enzymes and co-enzymes . During the cycle , acetyl - CoA ( 2 carbons ) + oxaloacetate ( 4 carbons ) yields citrate ( 6 carbons )
, which is rearranged to a more reactive form called isocitrate ( 6 carbons ) .
</item 3>

<item 4>
Cellular respiration
The electrons are finally transferred to exogenous oxygen and , with the addition of two protons , water is formed . Efficiency of ATP production The table
below describes the reactions involved when one glucose molecule is fully oxidized into carbon dioxide . It is assumed that all the reduced coenzymes are
oxidized by the electron transport chain and used for oxidative phosphorylation . Step coenzyme yield ATP yield Source of ATP Glycolysis preparatory phase − 2
Phosphorylation of glucose and fructose 6 - phosphate uses two ATP from the cytoplasm .
</item 4>

<item 5>
Cellular respiration
Obviously this reduces the theoretical efficiency of the whole process and the likely maximum is closer to 28 -- 30 ATP molecules . In practice the efficiency
may be even lower because the inner membrane of the mitochondria is slightly leaky to protons . Other factors may also dissipate the proton gradient creating an
apparently leaky mitochondria . An uncoupling protein known as thermogenin is expressed in some cell types and is a channel that can transport protons . When
this protein is active in the inner membrane it short circuits the coupling between the electron transport chain and ATP synthesis . The potential energy from
the proton gradient is not used to make ATP but generates heat . This is particularly important in brown fat thermogenesis of newborn and hibernating mammals .
Stoichiometry of aerobic respiration and most known fermentation types in eucaryotic cell . Numbers in circles indicate counts of carbon atoms in molecules , C6
is glucose C H O , C1 carbon dioxide CO . Mitochondrial outer membrane is omitted .
</item 5>

<item 6>
Cellular respiration
Aerobic respiration summed up 1 . Glycolysis : -- - 2 ATPs + Glucose → 2 Pyruvic Acid + 4 Hydrogen + 4 ATPs 2 . Formation of Acetyl CoA : -- - 2 Pyruvic Acid +
2 CoA → 2 Acetyl CoA + 2 Carbon Dioxide + 2 Hydrogen 3 . Krebs Cycle : -- - 2 Acetyl CoA + 3 O2 → 6 Hydrogen + 4 Carbon Dioxide + 2 ATPs 4 . Electron Transport
System : -- - 12 Hydrogen + 3 O2 → 6 Water + 32 ATPs Overall Reaction : -- - Glucose + 6 O2 → 6 Carbon Dioxide + 6 Water + 36 ATPs Glycolysis Out of the
cytoplasm it goes into the Krebs cycle with the acetyl CoA . It then mixes with CO and makes 2 ATP , NADH , and FADH . From there the NADH and FADH go into the
NADH reductase , which produces the enzyme .
</item 6>

<item 7>
Cellular respiration
Contents ( hide ) 1 Aerobic respiration 1.1 Aerobic respiration summed up 1.2 Glycolysis 1.3 Oxidative decarboxylation of pyruvate 1.4 Citric acid cycle 1.5
Oxidative phosphorylation 2 Efficiency of ATP production 3 Fermentation 4 Anaerobic respiration 5 See also 6 References 7 External links Aerobic respiration
Aerobic respiration ( red arrows ) is the main means by which both fungi and animals utilize chemical energy in the form of organic compounds that were
previously created through photosynthesis ( green arrow ) . Aerobic respiration requires oxygen ( O ) in order to create ATP . Although carbohydrates , fats ,
and proteins are consumed as reactants , it is the preferred method of pyruvate breakdown in glycolysis and requires that pyruvate enter the mitochondria in
order to be fully oxidized by the Krebs cycle .
</item 7>

<item 8>
Cellular respiration
Glycolysis pay - off phase Substrate - level phosphorylation 2 NADH 3 or 5 Oxidative phosphorylation : Each NADH produces net 1.5 ATP ( instead of usual 2.5 )
due to NADH transport over the mitochondrial membrane Oxidative decarboxylation of pyruvate 2 NADH 5 Oxidative phosphorylation Krebs cycle Substrate - level
phosphorylation 6 NADH 15 Oxidative phosphorylation 2 FADH Oxidative phosphorylation Total yield 30 or 32 ATP From the complete oxidation of one glucose
molecule to carbon dioxide and oxidation of all the reduced coenzymes . Although there is a theoretical yield of 38 ATP molecules per glucose during cellular
respiration , such conditions are generally not realized because of losses such as the cost of moving pyruvate ( from glycolysis ) , phosphate , and ADP (
substrates for ATP synthesis ) into the mitochondria . All are actively transported using carriers that utilize the stored energy in the proton electrochemical
gradient .
</item 8>

<item 9>
Cellular respiration
Mitochondrial outer membrane is omitted . According to some of newer sources the ATP yield during aerobic respiration is not 36 -- 38 , but only about 30 -- 32
ATP molecules / 1 molecule of glucose , because : ATP : NADH + H and ATP : FADH ratios during the oxidative phosphorylation appear to be not 3 and 2 , but 2.5
and 1.5 respectively . Unlike in the substrate - level phosphorylation , the stoichiometry here is difficult to establish . ATP synthase produces 1 ATP / 3 H.
However the exchange of matrix ATP for cytosolic ADP and Pi ( antiport with OH or symport with H ) mediated by ATP -- ADP translocase and phosphate carrier
consumes 1 H / 1 ATP as a result of regeneration of the transmembrane potential changed during this transfer , so the net ratio is 1 ATP : 4 H . The
mitochondrial electron transport chain proton pump transfers across the inner membrane 10 H / 1 NADH + H ( 4 + 2 + 4 ) or 6 H / 1 FADH ( 2 + 4 ) .
</item 9>

<item 10>
Cellular respiration
Biology textbooks often state that 38 ATP molecules can be made per oxidised glucose molecule during cellular respiration ( 2 from glycolysis , 2 from the Krebs
cycle , and about 34 from the electron transport system ) . However , this maximum yield is never quite reached because of losses due to leaky membranes as well
as the cost of moving pyruvate and ADP into the mitochondrial matrix , and current estimates range around 29 to 30 ATP per glucose . Aerobic metabolism is up to
15 times more efficient than anaerobic metabolism ( which yields 2 molecules ATP per 1 molecule glucose ) . However some anaerobic organisms , such as
methanogens are able to continue with anaerobic respiration , yielding more ATP by using other inorganic molecules ( not oxygen ) as final electron acceptors in
the electron transport chain . They share the initial pathway of glycolysis but aerobic metabolism continues with the Krebs cycle and oxidative phosphorylation
. The post-glycolytic reactions take place in the mitochondria in eukaryotic cells , and in the cytoplasm in prokaryotic cells . Aerobic respiration summed up 1
.
</item 10>
=== END ITEM id=4f5de9c200505e3a ===
