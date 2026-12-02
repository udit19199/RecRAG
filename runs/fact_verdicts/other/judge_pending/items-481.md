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

=== ITEM id=2c993cfa114c56ea ===
Gold sentences and facts:
Sentence 0: Only Mexico , Italy , France , Germany ( West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and South Korea .
  Fact 0.0: Only Mexico has hosted the event on two occasions.
  Fact 0.1: Only Italy has hosted the event on two occasions.
  Fact 0.2: Only France has hosted the event on two occasions.
  Fact 0.3: Only Germany has hosted the event on two occasions.
  Fact 0.4: Only Brazil has hosted the event on two occasions.
  Fact 0.5: Germany's hosting covers West Germany until shortly after the 1990 World Cup.
  Fact 0.6: Mexico City's Estadio Azteca is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.7: Rio de Janeiro's Maracanã is one of the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.8: Estadio Azteca and the Maracanã are the only venues ever to have hosted two FIFA World Cup finals.
  Fact 0.9: Only the 2002 FIFA World Cup had more than one host.
  Fact 0.10: The 2002 FIFA World Cup was split between Japan and South Korea.

Retrieved items:
<item 1>
FIFA World Cup hosts
FIFA World Cup bids 1930 Hungary Italy Netherlands Spain Sweden Uruguay 1934 Italy Sweden 1938 Argentina France Germany 1942 Brazil Germany 1946 None 1950
Brazil 1954 Switzerland 1958 Sweden 1962 Argentina Chile West Germany 1966 England West Germany Spain 1970 Argentina Mexico Italy Netherlands Spain West Germany
1978 Argentina Mexico 1982 Spain West Germany 1986 Canada Colombia Mexico United States 1990 Austria England France Greece Italy Soviet Union West Germany
Yugoslavia 1994 Brazil Morocco United States 1998 France Morocco Switzerland 2002 Japan -- South Korea Mexico 2006 Brazil England Germany Morocco South Africa
Egypt Libya -- Tunisia Morocco Nigeria South Africa 2014 Brazil Colombia 2018 Belgium -- Netherlands England Portugal -- Spain Russia 2022 Australia Japan Qatar
South Korea United States 2026 Canada -- Mexico -- United States Morocco 2030 Argentina -- Paraguay -- Uruguay England Notes : Bold entries are those chosen as
hosts Event cancelled due to World War II Colombia withdrew after being award event , which was re-awarded to Mexico Retrieved from ``
https://en.wikipedia.org/w/index.
</item 1>

<item 2>
FIFA World Cup hosts
Again , there was only one round of voting , with England defeating West Germany for the hosting position . Results : England , 34 votes West Germany , 27 votes
Spain withdrew 1970 FIFA World Cup ( edit ) Main article : 1970 FIFA World Cup Bids : Argentina Australia Colombia Japan Mexico Peru The FIFA Congress convened
in Tokyo , Japan on 8 October 1964 . One round of voting saw Mexico win the hosting duties over Argentina . Results : Mexico , 56 votes Argentina , 32 votes
Australia withdrew Colombia withdrew Japan withdrew Peru withdrew 1974 , 1978 , 1982 FIFA World Cups ( edit ) Main articles : 1974 FIFA World Cup , 1978 FIFA
World Cup , and 1982 FIFA World Cup Three hosts for the 1974 , 1978 , and 1982 World Cups were chosen in London , England on 6 July 1966 by the FIFA Congress .
Spain and West Germany , both facing each other in the running for hosting duties for the 1974 and 1982 World Cups , agreed to give one another a hosting job .
</item 2>

<item 3>
FIFA World Cup hosts
9 2.1 Champion England 1966 6 5 0 92 % 11 8 1.3 1.8 Champion Italy 1934 5 0 90 % 12 9 1.8 2.4 5 Champion West Germany 7 6 0 86 % 13 9 1.3 1.9 6 Champion
Argentina 1978 7 5 79 % 15 9 1.3 2.1 7 Runner - up Brazil 1950 6 75 % 22 6 16 2.7 3.7 8 Runner - up Sweden 1958 6 75 % 12 7 5 0.8 9 Third place Italy 1990 7 6 0
93 % 10 8 1.1 1.4 10 Third place Germany 2006 7 5 79 % 14 6 8 1.1 11 Third place Chile 1962 6 0 67 % 10 8 0.33 1.
</item 3>

<item 4>
FIFA World Cup hosts
The vote was held in Zürich ( for the third straight time ) on 4 July 1988 . The United States won the bid by receiving a little over half of the votes by the
Exco members . Results : United States , 10 votes Morocco , 7 votes Brazil , 2 votes Chile withdrew 1998 FIFA World Cup ( edit ) Main article : 1998 FIFA World
Cup Bids : England France Germany Morocco Switzerland This vote was held in Zürich for the fourth straight time on 1 July 1992 . Only one round of voting was
required to have France assume the hosting job over Morocco . Result : France , 12 votes Morocco , 7 votes Switzerland withdrew England withdrew Germany
withdrew 2002 FIFA World Cup ( edit ) Main article : 2002 FIFA World Cup Bids : South Korea / Japan Mexico On 31 May 1996 , the hosting selection meeting was
held in Zürich for the fifth straight time . A joint bid was formed between Japan and South Korea , and the bid was `` voted by acclamation '' , an oral vote
without ballots . The first joint bid of the World Cup was approved , edging out Mexico .
</item 4>

<item 5>
FIFA World Cup hosts
33 1.3 12 Fourth place South Korea 2002 7 57 % 8 6 0.3 1.1 13 Fourth place Brazil 2014 7 57 % 11 14 − 3 − 0.4 1.57 14 Quarter - final Mexico 1986 5 0 80 % 6 0.8
15 Quarter - final Mexico 1970 63 % 6 0.5 1.5 16 Quarter - final Switzerland 1954 0 50 % 11 11 0 0 2.8 17 Quarter - final France 1938 0 50 % 0 0 18 Second round
Spain 1982 5 40 % 5 − 1 − 0.2 0.8 19 Round of 16 Japan 2002 63 % 5 0.5 1.25 20 Round of 16 United States 1994 38 % − 1 − 0.3 0.8 21 Group stage South Africa 50
% 5 − 2 − 0.
</item 5>

<item 6>
FIFA World Cup hosts
1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile 1962 England 1966 Mexico 1970 West Germany 1974 Argentina 1978 Spain 1982 Mexico 1986 Italy 1990 United
States 1994 France 1998 South Korea / Japan 2002 Germany 2006 South Africa 2010 Brazil 2014 Russia 2018 Qatar 2022 2026 2030 2034 Qualification 1930 1934 1938
1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Finals 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986 1990 1994
1998 2002 2006 2014 2018 Squads 1930 1934 1938 1950 1954 1958 1962 1966 1970 1978 1982 1986
</item 6>

<item 7>
FIFA World Cup hosts
^ Jump up to : Joint bid by Libya and Tunisia . Host country performances ( edit ) Further information : National team appearances in the FIFA World Cup It is
widely considered that home advantage is common in the World Cup , with the host team usually performing above average . Of the eight countries that have won
the tournament , only Brazil and Spain were not champions at home , and both England and France had their only titles as hosts . Further , Sweden got to its
only final as hosts of the 1958 tournament , and only the Swedes and Brazilians finished as runner - up in home soil . The host country reached the semi-finals
thirteen times in twenty tournaments , and both Chile and South Korea had their only finishes on the top four at home . Only South Africa in 2010 managed to not
go past the group stage . # Performance Team Year Pld Win % GF GA GD GD / M GF / M Champion Uruguay 1930 0 0 100 % 15 12 3.8 Champion France 1998 7 6 0 93 % 15
13 1.9 2.
</item 7>

<item 8>
The article surveys World Cup host selection and tournament history. Uruguay hosted and won the inaugural 1930 tournament; Italy hosted in 1934 and France in
1938. The 1942 and 1946 Cups were cancelled due to World War II. Hosts later included Brazil, Switzerland, Sweden, Chile, England, Mexico, West Germany,
Argentina, Spain, Italy, the United States, France, South Korea and Japan, Germany, South Africa, and Russia. Qatar hosted in
</item 8>

<item 9>
FIFA World Cup hosts
Contents ( hide ) 1 List of hosts 2 1930 FIFA World Cup 3 1934 FIFA World Cup 4 1938 FIFA World Cup 5 Cancelled FIFA World Cups 1942 and 1946 6 1950 and 1954
FIFA World Cups 6.1 1949 bid 6.2 1951 bid 7 1958 FIFA World Cup 8 1962 FIFA World Cup 9 1966 FIFA World Cup 10 1970 FIFA World Cup 11 1974 , 1978 , 1982 FIFA
World Cups 11.1 1974 results 11.2 1978 results 11.3 1982 results 12 1986 FIFA World Cup 13 1990 FIFA World Cup 14 1994 FIFA World Cup 15 1998 FIFA World Cup 16
2002 FIFA World Cup 17 2006 FIFA World Cup 17.1 Controversy 18 2010 FIFA World Cup 18.1 Controversy 19 2014 FIFA World Cup 20 2018 and 2022 FIFA World Cups 20.1
Accusations of bribery 21
</item 9>

<item 10>
FIFA World Cup hosts
FIFA World Cup hosts - wikipedia FIFA World Cup hosts Jump to : navigation , search Map of FIFA World Cup final hosts , 1930 -- 2014 . Dark green : twice ;
middle green : once ; light green : planned until 2022 Sixteen countries have been FIFA World Cup hosts in the competition 's twenty tournaments since the
inaugural World Cup in 1930 . The organization at first awarded hosting to countries at meetings of FIFA 's congress . The choice of location was controversial
in the earliest tournaments , given the three - week boat journey between South America and Europe , the two centers of strength in football at the time . The
decision to hold the first cup in Uruguay , for example , led to only four European nations competing . The next two World Cups were both held in Europe . The
decision to hold the second of these , the 1938 FIFA World Cup , in France was controversial , as the South American countries had been led to understand that
the World Cup would rotate between the two continents . Both Argentina and Uruguay thus boycotted the tournament .
</item 10>

<item 11>
The list records FIFA World Cup host bids from 1930 to 2030. Hosts included Uruguay (1930), Italy (1934), France (1938), Brazil (1950), Switzerland (1954),
Sweden (1958), Chile (1962), England (1966), Mexico (1970, 1986), West Germany (1974), Argentina (1978), Spain (1982), United States (1994), France (1998),
Japan and South Korea
</item 11>

<item 12>
FIFA World Cup hosts
The FIFA Executive Committee confirmed it as the host country on 30 October 2007 by a unanimous decision . Result : 2014 FIFA bidding ( majority 12 votes )
Bidders Votes Round 1 Round 2 Brazil N / A N / A Argentina Withdrew Colombia Withdrew 2018 and 2022 FIFA World Cups ( edit ) Further information : 2018 and 2022
FIFA World Cup bids , 2018 FIFA World Cup , and 2022 FIFA World Cup 2018 Bids : Belgium / Netherlands England Spain / Portugal Russia 2022 Bids : Australia
Japan South Korea Qatar United States Wikinews has related news : FIFA receives eleven bids for 2018 and 2022 World Cups FIFA announced on 29 October 2007 that
it will no longer continue with its continental rotation policy , implemented after the 2006 World Cup host selection . The newest host selection policy is that
any country may bid for a World Cup , provided that their continental confederation has not hosted either of the past two World Cups . For the 2018 World Cup
bidding process , this meant that bids from Africa and South America were not allowed .
</item 12>

<item 13>
FIFA World Cup hosts
1962 1966 1970 1978 1982 1986 1990 1994 1998 2002 2006 2014 2018 Seedings 1998 2002 2006 2014 2018 Broadcasters 1998 2002 2006 2014 2018 Bids 2014 2018 and 2022
2026 2030 Records and statistics All - time table Goalscorers top goalscorers finals goalscorers hat - tricks own goals Penalty shoot - outs Player appearances
Red cards Referees Team appearances Teams with no appearances Miscellaneous Awards Balls Economics Final draw History Hosts Mascots Official films Official
songs Organisers Trophy Video games Notes : There was no qualification for the 1930 World Cup as places were given by invitation only . In 1950 , there was no
final ; the article is about the decisive match of the final group stage .
</item 13>

<item 14>
After early withdrawals and boycotts, FIFA alternated World Cup hosts between Europe and the Americas, then used Council votes. The United States won the 1994
bid; France was selected for 1998. Japan and South Korea jointly hosted 2002, despite logistical tensions. Brazil won the unopposed 2014 bid as rotation ended.
In 2010, Russia was chosen for 2018 and Qatar for 2022; allegations of bribery clouded the latter vote.
</item 14>

<item 15>
FIFA World Cup hosts
( PDF ) . PricewaterhouseCoopers . May 2010 . pp. 6 -- 7 . Retrieved 2 August 2014 . Jump up ^ Smallwood , John ( 11 June 2014 ) . `` Ultimate home field
advantage : Host nation luck '' . Philadelphia Daily News . Retrieved 2 August 2014 . External links ( edit ) FIFA World Cup Host Announcement Decision ( PDF )
FIFA World Cup hosts 1930 : Uruguay 1934 : Italy 1938 : France 1950 : Brazil 1954 : Switzerland 1958 : Sweden 1962 : Chile 1966 : England 1970 : Mexico 1974 :
West Germany 1978 : Argentina 1982 : Spain 1986 : Mexico 1990 : Italy 1994 : United States 1998 : France 2002 : South Korea & Japan 2006 : Germany 2010 : South
Africa 2014 : Brazil 2018 : Russia 2022 : Qatar FIFA World Cup Tournaments Uruguay 1930 Italy 1934 France 1938 Brazil 1950 Switzerland 1954 Sweden 1958 Chile
1962 England
</item 15>

<item 16>
FIFA World Cup hosts
2010 South Korea 2002 , 2022 Switzerland 1954 , 1998 Uruguay 1930 , 2030 Australia 2022 Belgium 2018 Egypt Greece 1990 Hungary 1930 Iran 1990 Libya Paraguay
2030 Portugal 2018 Qatar 2022 Sweden 1958 Tunisia ^ Jump up to : Bid by West Germany , which was joined by East Germany in 1990 to form the reunified nation of
Germany . ^ Jump up to : Joint bid by Argentina , Paraguay and Uruguay . ^ Jump up to : Colombia was originally chosen to host the 1986 World Cup , but withdrew
from hosting due to economic concerns . After a second bidding , Mexico was selected as the replacement host . ^ Jump up to : Joint bid by Canada , Mexico and
the United States . ^ Jump up to : Joint bid by Portugal and Spain . ^ Jump up to : Joint bid by Japan and South Korea . ^ Jump up to : Joint bid by Belgium and
the Netherlands . Jump up ^ Bid by the Soviet Union , which dissolved into multiple countries in 1991 and whose records are inherited by Russia .
</item 16>

<item 17>
FIFA World Cup hosts
1 Accusations of bribery 21 2026 FIFA World Cup 22 2030 FIFA World Cup 23 2034 FIFA World Cup 24 Total bids by country 25 Host country performances 26
References 27 External links List of hosts ( edit ) Year Host Continent Winner 1930 Uruguay South America Uruguay 1934 Italy Europe Italy 1938 France Europe
Italy 1942 Cancelled due to World War II 1946 Cancelled due to World War II 1950 Brazil South America Uruguay 1954 Switzerland Europe West Germany 1958 Sweden
Europe Brazil 1962 Chile South America Brazil 1966 England Europe England 1970 Mexico North America Brazil West Germany Europe West Germany 1978 Argentina South
America Argentina 1982 Spain Europe Italy 1986 Mexico North America Argentina 1990 Italy Europe West Germany 1994 United States North America Brazil 1998 France
Europe France 2002 South Korea / Japan Asia Brazil 2006 Germany Europe Italy South Africa Africa Spain 2014 Brazil South America Germany 2018 Russia Europe 2022
Qatar Asia 2026 TBD 2030 TBD 1930 FIFA World Cup ( edit ) Main article : 1930 FIFA World Cup Bids : Hungary Italy
</item 17>

<item 18>
World Cups were hosted by Uruguay (1930), Italy (1934), France (1938), Brazil (1950), Switzerland (1954), Sweden (1958), Chile (1962), England (1966), Mexico
(1970), West Germany (1974), Argentina (1978), Spain (1982), Mexico (1986), Italy (1990), United States (1994), France (1998), South Korea/Japan (2002), Germany
(2006),
</item 18>

<item 19>
FIFA World Cup hosts
1962 , 1966 , 1974 , 1982 , 2006 Argentina 5 1938 , 1962 , 1970 , 1978 , 2030 Mexico 1970 , 1978 , 1986 , 2002 , 2026 Morocco 1994 , 1998 , 2006 , 2010 , 2026
Spain 1930 , 1966 , 1974 , 1982 , 2018 Brazil 1950 , 1994 , 2006 , 2014 England 1966 , 1990 , 2006 , 2018 United States 1986 , 1994 , 2022 , 2026 Italy 1930 ,
1934 , 1990 Japan 1970 , 2002 , 2022 Canada 1986 , 2026 Chile 1962 , 2014 Colombia 1986 , 2014 France 1938 , 1998 Netherlands 1930 , 2018 Russia 1990 , 2018
South Africa 2006 , 2010 South Korea 2002 , 2022 Switzerland 1954 ,
</item 19>

<item 20>
FIFA World Cup hosts
Both Argentina and Uruguay thus boycotted the tournament . The first tournament following World War II , held in Brazil in 1950 , had three teams withdraw due
to either financial problems or disagreements with the organization . To avoid any future boycotts or controversy , FIFA began a pattern of alternation between
the Americas and Europe , which continued until the 2002 FIFA World Cup in Asia . The system evolved so that the host country is now chosen in a vote by FIFA 's
Council ( former Executive Committee ) . This is done under an exhaustive ballot system . The decision is currently made roughly seven years in advance of the
tournament , though the hosts for the 2022 tournament were chosen at the same time as those for the 2018 tournament . Only Mexico , Italy , France , Germany (
West Germany until shortly after the 1990 World Cup ) and Brazil have hosted the event on two occasions . Mexico City 's Estadio Azteca and Rio de Janeiro 's
Maracanã are the only venues ever to have hosted two FIFA World Cup finals . Only the 2002 FIFA World Cup had more than one host , being split between Japan and
South Korea .
</item 20>
=== END ITEM id=2c993cfa114c56ea ===

=== ITEM id=c8fa29870671f10e ===
Gold sentences and facts:
Sentence 0: Enrico Cocozza (6 November 1921 – 27 December 1997), was a Scottish filmmaker who won many film awards during the 1940s and 1950s.
  Fact 0.0: Enrico Cocozza was born on 6 November 1921.
  Fact 0.1: Enrico Cocozza died on 27 December 1997.
  Fact 0.2: Enrico Cocozza was a Scottish filmmaker.
  Fact 0.3: Enrico Cocozza won many film awards during the 1940s and 1950s.
Sentence 1: ", which was nominated for the Academy Award for Best Foreign Language Film.
  Fact 1.0: A film was nominated for the Academy Award for Best Foreign Language Film.
  Fact 1.1: The film whose title is quoted in this fragment was nominated for the Academy Award for Best Foreign Language Film.

Retrieved items:
<item 1>
Salaam Bombay!
Salaam Bombay!

 is a 1988 Hindi film directed by Mira Nair, and screenwritten by her longtime creative collaborator, Sooni Taraporevala.

 The film chronicles the day-to-day life of children living on the streets of Bombay, India's biggest city.

 It won the National Film Award for Best Feature Film in Hindi, the National Board of Review Award for Top Foreign Film, the Golden Camera and Audience Awards
at the Cannes Film Festival, and three awards at the Montréal World Film Festival.

 The film was India's second film submission to be nominated for the Academy Award for Best Foreign Language Film.

 The film was among the list of "The Best 1,000 Movies Ever Made" by "The New York Times".
</item 1>

<item 2>
Howard Barish
Howard Barish is an Oscar nominated, Emmy award winning producer and director known for his producing partnership with acclaimed director, writer Ava DuVernay.

 Their most recognized project to date, "13TH", is a 2016 American documentary from Netflix directed by DuVernay.

 Centered on race in the United States criminal justice system, the critically lauded film is titled after the Thirteenth Amendment to the United States
Constitution, which outlawed slavery (unless as punishment for a crime).

 It argues that slavery is being effectively perpetuated through mass incarceration.
</item 2>

<item 3>
Illusions &amp; Mirrors
Illusions & Mirrors is a 2013 short film directed by Iranian-born American artist and filmmaker Shirin Neshat.

 The film, shot in black-and-white, stars Tarek Aylouch, Michael Markiewicz, and the Israeli-born American actress Natalie Portman.

 The film was commissioned by Dior, for which Portman is a spokesmodel, for the Miss Dior Expo at the Grand Palais, Paris.

 Shirin Neshat said that the film is a tribute to the black-and-white silent films made by such surrealist filmmakers as Man Ray, Jean Cocteau, Luis Buñuel, and
Maya Deren.
</item 3>

<item 4>
Two Brides and a Baby
Two Brides and a Baby is a 2011 Nigerian romantic drama film directed by Teco Benson, starring Keira Hewatch, Kalu Ikeagwu, OC Ukeje, Chelsea Eze, Stella
Damasus-Aboderin and Okey Uzoeshi.

 It premiered on November 17, 2011.

 It received awards and nominations at Africa Movie Academy Awards, Best of Nollywood Awards and Africa Magic Viewers Choice Awards.
</item 4>

<item 5>
In the Mirror of Maya Deren
The documentary In the Mirror of Maya Deren ("Im Spiegel der Maya Deren", 2002) is a film about avant garde filmmaker Maya Deren (1917-1961) by Austrian film
maker Martina Kudlacek.

 It is based on the biography "The Legend of Maya Deren".
</item 5>

<item 6>
Loveleen Tandan
Loveleen Tandan is an Indian film director and casting director.

 She is the "Co-Director: India" of the four time Golden Globe, seven time BAFTA Award and eight Academy Award winning (including best picture) "Slumdog
Millionaire" (2008), for which she shared a New York Film Critics Online Award, Rotterdam International Film Festival Award and Amanda Awards, Norway, of "Best
Director" with Danny Boyle.

 She has also been the Casting Director for several other films, including the Golden Lion winning and Golden Globe nominated "Monsoon Wedding" (2001) and the
BAFTA Award nominated "Brick Lane" (2007).

 She has been a Casting Consultant for the Gotham Award and Independent Spirit Award nominated film "The Namesake" (2007).
</item 6>

<item 7>
Filmworks X: In the Mirror of Maya Deren
Filmworks X: In the Mirror of Maya Deren features a score for film by John Zorn.

 The album was released on Zorn's own label, Tzadik Records, in 2001 and contains music that Zorn wrote and recorded for the documentary film "In the Mirror of
Maya Deren" on the life and work of Maya Deren directed by Martina Kudlácek.
</item 7>

<item 8>
Nitish Roy
Nitish Roy is an Indian film art director, production designer, and costume designer in Hindi cinema and a Bengali Film Director, who is also known for his work
with art cinema directors, Shyam Benegal, Mrinal Sen and Govind Nihlani, Hindi mainstream cinema, directors like Rajkumar Santoshi, as well as international
directors like Mira Nair and Gurinder Chadha.
</item 8>

<item 9>
Ava DuVernay
Ava Marie DuVernay ( ; born August 24, 1972) is an American director, screenwriter, film marketer, and film distributor.

 At the 2012 Sundance Film Festival, DuVernay won the Best Director Prize for her second feature film "Middle of Nowhere", becoming the first African-American
woman to win the award.

 For her work in "Selma" (2014), DuVernay was the first black female director to be nominated for a Golden Globe Award.

 With "Selma", she was also the first black female director to have her film nominated for the Academy Award for Best Picture.

 In 2017, she was nominated for the Academy Award for Best Documentary Feature for her film "13th" (2016).
</item 9>

<item 10>
Academy Award for Best Film Editing
The Academy Award for Best Film Editing is one of the annual awards of the Academy of Motion Picture Arts and Sciences (AMPAS).

 Nominations for this award are closely correlated with the Academy Award for Best Picture.

 For 33 consecutive years, 1981 to 2013, every Best Picture winner had also been nominated for the Film Editing Oscar, and about two thirds of the Best Picture
winners have also won for Film Editing.

 Only the principal, "above the line" editor(s) as listed in the film's credits are named on the award; additional editors, supervising editors, etc. are not
currently eligible.

 The nominations for this Academy Award are determined by a ballot of the voting members of the Editing Branch of the Academy; there were 220 members of the
Editing Branch in 2012.

 The members may vote for up to five of the eligible films in the order of their preference; the five films with the largest vote totals are selected as
nominees.

 The Academy Award itself is selected from the nominated films by a subsequent ballot of all active and life members of the Academy.
</item 10>

<item 11>
Maya Deren Award
The American Film Institute Award for Independent Film and Video Artists, subtitled and generally known as the Maya Deren Award, was an award presented to
filmmakers and video artists by the American Film Institute to honor independent filmmaking.

 Named for the avant-garde experimental film artist Maya Deren, it was given from 1986 through 1996.
</item 11>

<item 12>
Takeshi Fukunaga
Takeshi Fukunaga is a Japanese filmmaker based in New York.

 His first feature film, "Out of My Hand" (2015) premiered in the Panorama section at the 65th Berlin International Film Festival and won the Top Prize at the
2015 Los Angeles Film Festival.

 The film was later released worldwide through Ava DuVernay’s distribution company, ARRAY.

 Takeshi was nominated for the John Cassavetes Award at the 2016 Independent Spirit Awards.

 In 2017, he was selected for The Residence by Cannes Film Festival's Cinéfondation to develop his second feature film.
</item 12>

<item 13>
Mira Nair
Mira Nair (born 15 October 1957) is an Indian American filmmaker based in New York City.

 Her production company, Mirabai Films, specializes in films for international audiences on Indian society, whether in the economic, social or cultural spheres.

 Among her best known films are "Mississippi Masala", "The Namesake", the Golden Lion-winning "Monsoon Wedding" and "Salaam Bombay!

", which was nominated for the Academy Award for Best Foreign Language Film.
</item 13>

<item 14>
Enrico Cocozza
Enrico Cocozza (6 November 1921 – 27 December 1997), was a Scottish filmmaker who won many film awards during the 1940s and 1950s.

 His often surreal films were mainly filmed in and around the town of Wishaw in Scotland, where his family owned the popular Belhaven Cafe.

 These include "Chick's Day" (1950), a prize winner at the 1951 Scottish Amateur Film Festival, "The Living Ghost" (1957), and "Glasgow's Docklands" (1959).

 Illness later forced him to give up making films and he spent most of his working life teaching at the University of Strathclyde in Glasgow.

 In 2001 he was the subject of the Channel 4 documentary "Artery: the Story of Enrico Cocozza".
</item 14>

<item 15>
Cate Blanchett
Catherine Elise Blanchett, {'1': ", '2': ", '3': ", '4': "} ( ; born 14 May 1969) is an Australian actress and theatre director.

 She has received international acclaim and many accolades, including two Academy Awards, three Golden Globe Awards, three BAFTA Awards, six AACTA Awards, and
three Screen Actors Guild Awards. Blanchett came to international attention for her role as Elizabeth I of England in Shekhar Kapur's 1998 film "Elizabeth", for
which she won the BAFTA Award for Best Actress, the Golden Globe Award, and earned her first Academy Award for Best Actress nomination.

 Her portrayal of Katharine Hepburn in Martin Scorsese's 2004 film "The Aviator" brought her critical acclaim and many accolades, including the Academy Award
for Best Actress in a Supporting Role, making her the only actor to win an Oscar for portraying another Oscar-winning actor.

 In 2013, she starred as Jasmine Francis in Woody Allen's "Blue Jasmine", for which she won numerous accolades including the Academy Award for Best Actress.
</item 15>

<item 16>
Eric Aghimien
Eric Enomamien Aghimien is a Nigerian director, producer, screenwriter and editor.

 His debut feature film, "A Mile from Home" won awards at both the 2014 Africa Magic Viewers Choice Awards and the 10th Africa Movie Academy Awards.
</item 16>

<item 17>
Beena Paul
Beena Paul, also spelled Bina Paul, and also known by her married name Beena Paul Venugopal, is an Indian film editor who works mainly in Malayalam-language
films.

 A graduate of the University of Delhi, she completed a course on film editing from the Film and Television Institute of India (FTII), Pune, in 1983.

 She is the recipient of two National Film Awards and three Kerala State Film Awards.

 She has held several positions including the artistic director of International Film Festival of Kerala (IFFK) and the deputy director of Kerala State
Chalachitra Academy.

 She is married to cinematographer Venu since 1983.
</item 17>

<item 18>
The Namesake (film)
The Namesake is a 2006 Indian-American drama film which was released in the United States on 9 March 2007, following screenings at film festivals in Toronto and
New York City.

 It was directed by Mira Nair and is based upon the novel of the same name by Jhumpa Lahiri, who appeared in the movie.

 Sooni Taraporevala wrote the screenplay.

 The film received positive reviews from American critics.

 The film stars Tabu, Irrfan Khan, Kal Penn and Sahira Nair.
</item 18>

<item 19>
Radha Bharadwaj
Radha Bharadwaj is an Indian filmmaker, film producer and screenwriter.

 She moved to the United States in her late teens to study film.

 Bharadwaj's screenwriting and directing feature debut is "Closet Land".

 The surreal psychological drama was released by Universal Pictures in 1991, making Radha Bharadwaj the first director of Indian descent to have a film released
by a major Hollywood studio.

 "Closet Land" stars Alan Rickman and Madeleine Stowe.

 Ron Howard and Brian Grazer produced the feature.

 The screenplay for "Closet Land" won the Nicholl Screenwriting Fellowship sponsored by the Academy of Motion Picture Arts and Sciences, among others.
</item 19>

<item 20>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 20>
=== END ITEM id=c8fa29870671f10e ===

=== ITEM id=5706ec4c9d0eb0dd ===
Gold sentences and facts:
Sentence 0:  It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style theme.
  Fact 0.0: The referenced piece plays during the opening sequence.
  Fact 0.1: Danny Elfman composed the piece in 1989.
  Fact 0.2: Danny Elfman composed the piece after Matt Groening approached him.
  Fact 0.3: Matt Groening is the series creator.
  Fact 0.4: Matt Groening requested a retro-style theme.
Sentence 1:  Clausen has scored or orchestrated music for more than 30 films and television shows, including "Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's Day Off".
  Fact 1.0: Clausen has scored or orchestrated music for more than 30 films and television shows.
  Fact 1.1: Clausen has scored or orchestrated music for 'Moonlighting'.
  Fact 1.2: Clausen has scored or orchestrated music for 'The Naked Gun'.
  Fact 1.3: Clausen has scored or orchestrated music for 'ALF'.
  Fact 1.4: Clausen has scored or orchestrated music for 'Ferris Bueller's Day Off'.

Retrieved items:
<item 1>
The Godfather (soundtrack)
The Godfather is the soundtrack from the film of the same name, released in 1972 by Paramount Records, and in 1991 on compact disc by MCA.

 Unless noted, the cues were composed by Nino Rota and conducted by Carlo Savina (who was credited on the LP, but not the CD).

 The song "I Have but One Heart" is sung by Al Martino, who performed it in the film as character Johnny Fontane.
</item 1>

<item 2>
The Man from Snowy River (soundtrack)
"The Man from Snowy River is the original motion picture soundtrack from the 1982 film "The Man from Snowy River".
</item 2>

<item 3>
Diwa de Leon
Diwa de Leon is a composer, arranger and musician based in Manila, Philippines.

 He makes music mainly for television shows, films, and stage productions.

 His most notable work is his arrangement of GMA Network's "Survivor Philippines" theme music.

 His songs included in "Emir".

 He won the Cinema One Originals Best Musical Score award for his work on the film "Kolorete" and Best Music Score for "Kamera Obskura" at the 8th Cinemalaya
Independent Film Festival.

 He is also a founding member of the world music group Makiling.

 His first mainstream film project is Mamarazzi produced by Regal Films.
</item 3>

<item 4>
The Simpsons Theme
"The Simpsons" Theme", also referred to as "The Simpsons" Main Title Theme" in album releases, is the theme music of the animated television series "The
Simpsons".

 It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style
theme.

 The piece, which took 3 days, 2 hours, 48 minutes, and 19 seconds to create, has been noted by Elfman as the most popular of his career.

 The theme, as used for the opening sequence, was re-arranged during season 2, and the current arrangement by Alf Clausen was introduced at the beginning of the
third season.
</item 4>

<item 5>
James Dooley (composer)
James Michael "Jim" Dooley (born August 22, 1976 in New York City, New York) is an American film score composer.

 Dooley studied music at New York University, majoring in music composition.

 After finishing the university he moved to Los Angeles, where he studied music with prolific film score composers Christopher Young, Elmer Bernstein and
Leonard Rosenman.

 In 1999, he started working for Hans Zimmer as his chief technical assistant.

 He works in Santa Monica, in Hans Zimmer's film music studio Remote Control Productions (formerly "Media Ventures").

 He composed, arranged, and orchestrated music for films like "" and "The Da Vinci Code".

 He also composed music for "inFAMOUS 2", the Epic Mickey series and worked with Celldweller and Tarja Turunen.

 He released his debut album, "Veiled Nation", in 2013.
</item 5>

<item 6>
Angelo Badalamenti
Angelo Badalamenti (born March 22, 1937) is an American composer, best known for his work scoring films for director David Lynch, notably "Blue Velvet", the
"Twin Peaks" saga (1990–1992, 2017), "The Straight Story" and "Mulholland Drive".

 Badalamenti received the 1990 Grammy Award for Best Pop Instrumental Performance for his ""Twin Peaks" Theme", and has received a Lifetime Achievement Award
from the World Soundtrack Awards and the Henry Mancini Award from the American Society of Composers, Authors and Publishers.
</item 6>

<item 7>
Jimmy Bryant (singer)
James Howard Bryant (born June 2, 1929) is a singer, arranger and composer.

 He is most well known for providing the singing voice of Tony (played onscreen by Richard Beymer) in the 1961 film musical "West Side Story".

 While he received no screen credit, he states that Beymer was "a nice guy, and every time he did an interview he would mention my name."

 He also sang for James Fox in the 1967 film musical "Thoroughly Modern Millie", and sang in "The Telephone Hour" number in "Bye Bye Birdie".

 He also sang in the group that performed the theme song of the TV series "Batman".
</item 7>

<item 8>
Batman (album)
Batman is the eleventh studio album by American recording artist Prince and the soundtrack album to the 1989 film "Batman".

 It was released on June 20, 1989 by Warner Bros.

 Records.

 As a Warner Bros. stablemate, Prince's involvement in the soundtrack was designed to leverage the media company's contract-bound talent as well as fulfill the
artist's need for a commercial (if not critical) revival.

 The result was yet another multi-platinum successful cross-media enterprise by Warner Bros., in the vein of "Purple Rain".

 The album was No. 1 on the "Billboard" albums chart for six consecutive weeks.

 It has sold over eleven million copies worldwide.

 In 2016, film critic Matt Zoller Seitz praised Prince's songs and music videos for "Batman", more so than the film itself, stating that his songs "suggest a
goofy, perverse, sensuous, somewhat introverted Batman film that so far we've never gotten from anyone", and arguing that Prince's music videos "are more
psychologically perceptive than any of the Batman films."
</item 8>

<item 9>
Romeo and Juliet (1968 film soundtrack)
The soundtrack for the 1968 film "Romeo and Juliet" was composed and conducted by Nino Rota.

 It was originally released as a vinyl record, containing nine entries, most notably the song "What Is a Youth", composed by Nino Rota, written by Eugene Walter
and performed by Glen Weston.

 The music score won a Silver Ribbon award of the Italian National Syndicate of Film Journalists in 1968 and was nominated for two other awards (BAFTA Award for
Best Film Music in 1968 and Golden Globe Award for Best Original Score in 1969).
</item 9>

<item 10>
Batman (score)
Batman: Original Motion Picture Score is the score album for the 1989 film "Batman" by Danny Elfman.

 According to the "Batman" DVD Special Edition, Elfman said that producer Jon Peters was not sure about him as a composer until Tim Burton made him play the
main titles.

 Elfman admitted he was stunned when Peters announced that the score would be released on its own album, as releasing a separate score album for a film was
something that was rarely done in the 1980s.

 Elfman's "The Batman Theme" went on to become an iconic piece.

 It served as the basis for the theme music of "", which premiered in 1992, although this was later changed.

 Some parts of the Elfman score are also heard in "", "" and "".

 Parts are also played in the queue, and on the station platform of Batman the Ride at various Six Flags theme parks.
</item 10>

<item 11>
Larry Groupé
Lawrence Nash Groupé, born April 1957, best known as Larry Groupé, is an American film score composer for Immediate Music's offshoot label, Imperativa Records.

 Groupé has composed and orchestrated music for dozens of films and television programs.

 His most popular works include the score for Rod Lurie's movies "Deterrence" and "The Contender".

 Groupé has been nominated four times for an Emmy award, and won three.

 In 2004, he was nominated for an Emmy for the best original score for the TV series "Line of Fire".

 He later won Emmys for the score of the documentary film "," for the short subject film "Residue," about the US early involvement in Cambodia, and for .
</item 11>

<item 12>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 12>

<item 13>
Brian Ralston
Brian Ralston (born April 12, 1974) is a composer and musician living in Los Angeles.

 Ralston is a graduate of the University of Arizona and the USC Thornton School of Music Scoring for Motion Pictures and Television program.

 Brian's latest film is the 2017 drama Rose starring Cybill Shepherd, James Brolin and Pam Grier.

 In 2012 he scored the 20th Century Fox inspirational sports film Crooked Arrows, starring Brandon Routh, directed by Steve Rash.

 He has also composed music for the television series "Angel" (Season 4) and scores to the theatrical motion pictures "9/Tenths", directed by Bob Degus
("Pleasantville") starring Gabrielle Anwar, Henry Ian Cusick and Dave Ortiz, the Magnolia Pictures teen heist movie Graduation directed by Mike Mayer and
starring Adam Arkin, Shannon Lucio, Chris Marquette, Riley Smith and Chris Lowell, and the dramatic feature Don't Fade Away directed by Luke Kasdan, starring
Beau Bridges, Mischa Barton and Ryan Kwanten.
</item 13>

<item 14>
Batman (1989 film)
Batman is a 1989 American superhero film directed by Tim Burton and produced by Jon Peters and Peter Guber, based on the DC Comics character of the same name.

 It is the first installment of Warner Bros.' initial "Batman" film series.

 The film stars Michael Keaton as Bruce Wayne/Batman and Jack Nicholson as The Joker, alongside Kim Basinger, Robert Wuhl, Pat Hingle, Billy Dee Williams,
Michael Gough and Jack Palance.

 The film takes place early in the title character's war on crime, and depicts a battle with his arch-nemesis the Joker.
</item 14>

<item 15>
Alf Clausen
Alf Heiberg Clausen (born March 28, 1941) is an American film and television composer.

 He is best known for his work scoring many episodes of "The Simpsons", of which he had been the sole composer between 1990 and 2017.

 Clausen has scored or orchestrated music for more than 30 films and television shows, including "Moonlighting", "The Naked Gun", "ALF" and "Ferris Bueller's
Day Off".
</item 15>

<item 16>
The Godfather Part II (soundtrack)
The Godfather Part II is the soundtrack from the movie of the same name, released in 1974 by ABC, and 1991 on compact disc by MCA.

 The original score was composed by Nino Rota and conducted by Carmine Coppola, who also provided source music for the film.

 Rota expands upon two of the three main themes from the first film: "The Godfather Waltz" and "Michael's Theme", while "The Love Theme" from the first film
makes a brief appearance during a flashback sequence ("Remember Vito Andolini").

 There are several new themes, including one for Kay (Diane Keaton), and two for young Vito (Robert De Niro): "The Immigrant Theme" and "The Tarantella",
introduced in "A New Carpet".
</item 16>

<item 17>
Disney's Adventures of the Gummi Bears
The show is well-remembered for its theme music, written by Michael and Patty Silversher and creation of "gummiberry juice" which was a type of magic potion,
granting abilities, which allowed them to bounce away from their hunters.

 The theme song was performed by Joseph Williams, son of composer John Williams and one-time lead singer of Toto.
</item 17>

<item 18>
Michelangelo Sosnowitz
Michelangelo Sosnowitz (born August 21, 1973) is an American music composer.

 His works include ballet, musical theater, electronic and popular music, as well as commercial, television and film.

 His feature film scores include A Novel Romance, winner Best Film at the NYC International Independent Film Festival, the Dan Fogler directorial debut
Hysterical Psycho and the Deborah Kampmeier film Split.

 His original ballet 'Petrouchka' won Best Choreography at NYMF 2010.

 He wrote the opening theme music to The History Channel show Battles BC and original theme music for ENTV, Deadline Hollywood BlackTreeMedia and other PMC
programming.

 He also wrote the score and theme music to the Colin Quinn Web series COP SHOW.

 Original Off-Broadway musicals include Crazy Head Space and Love in the MIddle Ages.
</item 18>

<item 19>
Return to Snowy River
Return to Snowy River is the original motion picture soundtrack from the 1988 film "The Man from Snowy River II".

 The soundtrack album is named after the American title for the film.
</item 19>

<item 20>
Buddy Baker (composer)
Norman Dale "Buddy" Baker (January 4, 1918 – July 26, 2002) was an American composer who, together with Paul J. Smith, scored many Disney films, such as "The
Apple Dumpling Gang" in 1975, "The Apple Dumpling Gang Rides Again" in 1979, "The Shaggy D.A." in 1976, "The Many Adventures of Winnie the Pooh" in 1977, and
"The Fox and the Hound" in 1981.
</item 20>
=== END ITEM id=5706ec4c9d0eb0dd ===

=== ITEM id=588b4d2f7523e56f ===
Gold sentences and facts:
Sentence 0: The Pakistani National Assembly ( Urdu : قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority .
  Fact 0.0: The Pakistani National Assembly is the lower house of the bicameral Majlis-e-Shura.
  Fact 0.1: The Urdu name of the Pakistani National Assembly is Qaumī Asimbli'e Pākistān.
  Fact 0.2: The Majlis-e-Shura also comprises the President of Pakistan.
  Fact 0.3: The Majlis-e-Shura also comprises the Senate, which is the upper house.
  Fact 0.4: The National Assembly convenes at Parliament House in Islamabad.
  Fact 0.5: The Senate convenes at Parliament House in Islamabad.
  Fact 0.6: The National Assembly is a democratically elected body.
  Fact 0.7: The National Assembly has a total of 332 members.
  Fact 0.8: The members of the National Assembly are referred to as Members of the National Assembly (MNAs).
  Fact 0.9: 272 members of the National Assembly are directly elected.
  Fact 0.10: 70 members of the National Assembly hold reserved seats for women and religious minorities.
  Fact 0.11: A political party must secure 172 seats to obtain a majority.
  Fact 0.12: A political party must secure 172 seats to preserve a majority.

Retrieved items:
<item 1>
National Assembly of Pakistan
- 26 ( Bannu ) NA - 27 ( Lakki Marwat ) NA - 28 ( Buner ) NA - 29 ( Swat - I ) NA - 30 ( Swat - II ) NA - 31 ( Shangla ) NA - 32 ( Chitral ) NA - 33 ( Upper Dir
- cum - Lower Dir ) NA - 34 ( Lower Dir ) NA - 35 ( Malakand ) National Assembly constituencies from Islamabad and FATA ( NA - 36 to NA - 49 ) NA - 36 ( Tribal
Area - I ) NA - 37 ( Tribal Area - II ) NA - 38 ( Tribal Area - III ) NA - 39 ( Tribal Area - IV ) NA - 40 ( Tribal Area - V ) NA - 41 ( Tribal Area - VI ) NA -
42 ( Tribal Area - VII ) NA - 43 ( Tribal Area - VIII ) NA - 44 ( Tribal Area - IX ) NA - 45 ( Tribal Area - X ) NA - 46 ( Tribal Area - XI ) NA - 47 ( Tribal
Area - XII ) NA - 48 ( Islamabad - I ) NA - 49 ( Islamabad -
</item 1>

<item 2>
National Assembly of Pakistan
- I ) NA - 189 ( Bahawalnager - II ) NA - 190 ( Bahawalnagar - III ) NA - 191 ( Bahawalnagar - IV ) NA - 192 ( Rahim Yar Khan - I ) NA - 193 ( Rahim Yar Khan -
II ) NA - 194 ( Rahim Yar Khan - III ) NA - 195 ( Rahim Yar Khan - IV ) NA - 196 ( Rahim Yar Khan - V ) NA - 197 ( Rahim Yar Khan - VI ) National Assembly
constituencies from Sindh ( NA - 198 to NA - 258 ) NA - 198 ( Sukkur - I ) NA - 199 ( Sukkur - II ) NA - 200 ( Ghotki - I ) NA - 201 ( Ghotki - II ) NA - 202 (
Shikarpur - I ) NA - 203 ( Shikarpur - II ) NA - 204 ( Larkana - I ) NA - 205 ( Larkana - II ) NA - 206 ( Larkana - III ) NA - 207 ( Larkana - IV ) NA -
</item 2>

<item 3>
National Assembly of Pakistan
Education institutions Feudalism Gender discrimination Healthcare hospitals Human rights LGBT Marriage Media Naming List of Pakistanis Prostitution Religion
Social clubs Time Urbanisation Women Demographics Diaspora Ethnicity Immigration Languages Urdu Arts Architecture Cinema films Dance Festivals Folklore
Literature Mushaira Music Philosophy Textiles Theatre Lifestyle Clothing Shalwar kameez Mehndi Cuisine Etiquette Gun culture Nationalism flags public holidays
songs symbols Sports Athletics Baseball Boxing Cricket Cycling Field hockey Football Gilli - danda Golf Kabaddi Motorsport Marathon ( Lahore ) Olympics
Paralympics Polo Rugby Squash Swimming Tennis Places Botanical gardens Cemeteries Churches Forts Gurdwaras Hindu temples Libraries Mausolea and shrines Mosques
Museums Parks Stadiums World Heritage Sites Zoos Portal Commons ( hide ) Constituencies of National Assembly of Pakistan National Assembly seats by Province
National Assembly constituencies from Khyber Pakhtunkhwa ( NA - 1 to NA - 35 ) NA - 1 ( Peshawar - I ) NA - 2 ( Peshawar - II ) NA - 3 ( Peshawar - III ) NA - 4
( Peshawar - IV ) NA - 5 ( Nowshera -
</item 3>

<item 4>
National Assembly of Pakistan
The Public Accounts Committee has a special role to review the report of the Auditor General . Senate , the upper house of the Parliament , has equal
representation from the federating units balancing the provincial inequality in the National Assembly , where the number of members is based on population of
the provinces . The Senate 's role is to promote national cohesion and harmony , and work as a stabilizing factor of the federation . The Senate numbers a total
of 104 members who serve six - year terms which are alternated so that half the senators are up for re-election by the electoral college every three years . The
National Assembly consists of 332 members . The Constitution empowers the President to dissolve the National Assembly , but the Senate is not subject to
dissolution . Only the Parliament can amend the Constitution , by two - thirds majority vote separately in each House . Members of National Assembly ( edit )
See also : List of Pakistan National Assembly Seats Qualifications ( edit ) The Constitution of Pakistan lists a number of requirements for members of the
National Assembly in Article 62 .
</item 4>

<item 5>
National Assembly of Pakistan
( Karachi - XIII ) NA - 252 ( Karachi - XIV ) NA - 253 ( Karachi - XV ) NA - 254 ( Karachi - XVI ) NA - 255 ( Karachi - XVII ) NA - 256 ( Karachi - XVIII ) NA -
257 ( Karachi - XIX ) NA - 258 ( Karachi - XX ) National Assembly constituencies from Balochistan ( NA - 259 to NA - 272 ) NA - 259 ( Quetta ) NA - 260 ( Quetta
- cum - Chagai - cum - Mastung ) NA - 261 ( Pishin - cum - Ziarat ) NA - 262 ( Killa Abdullah ) NA - 263 ( Loralai ) NA - 264 ( Zhob - cum - Killa Saifullah )
NA - 265 ( Sibi - cum - Kohlu - cum - Dera Bugti ) NA - 266 ( Nasirabad ) NA - 267 ( Kachhi ) NA - 268 ( Kalat - cum - Mastung ) NA - 269 ( Khuzdar ) NA - 270 (
Awaran - cum - Lasbela ) NA - 271 ( Kharan -
</item 5>

<item 6>
National Assembly of Pakistan
- 4 ( Peshawar - IV ) NA - 5 ( Nowshera - I ) NA - 6 ( Nowshera - II ) NA - 7 ( Charsadda - I ) NA - 8 ( Charsadda - II ) NA - 9 ( Mardan - I ) NA - 10 ( Mardan
- II ) NA - 11 ( Mardan - III ) NA - 12 ( Swabi - I ) NA - 13 ( Swabi - II ) NA - 14 ( Kohat ) NA - 15 ( Karak ) NA - 16 ( Hangu ) NA - 17 ( Abbottabad - I ) NA
- 18 ( Abbottabad - II ) NA - 19 ( Haripur ) NA - 20 ( Mansehra - I ) NA - 21 ( Mansehra - II ) NA - 22 ( Battagram ) NA - 23 ( Kohistan ) NA - 24 ( D.I. Khan )
NA - 25 ( D.I. Khan - cum - Tank ) NA - 26 ( Bannu ) NA - 27 ( Lakki Marwat ) NA -
</item 6>

<item 7>
National Assembly of Pakistan
2013 Results of the Pakistani general election , 2013 ( edit ) # Political Party Votes % Elected seats before independents joined Elected seats after
independents joined Reserved seats ( Women ) Reserved seats ( Minorities / Non-Muslims ) Total Pakistan Muslim League ( N ) 14,874,104 32.77 % 129 147 36 6 189
Pakistan Peoples Party 6,911,218 15.23 % 33 33 8 42 Pakistan Tehreek - e-Insaf 7,679,954 16.92 % 28 28 6 35 Muttahida Qaumi Movement 2,456,153 5.41 % 19 19 24 5
Jamiat Ulema - e-Islam ( F ) 1,461,371 3.22 % 11 11 15 6 Pakistan Muslim League ( F ) 1,072,846 2.36 % 5 5 0 6 7 Jamaat - e-Islami 963,909 2.12 % 0 8
Pakhtunkhwa Milli Awami Party 214,631 0.
</item 7>

<item 8>
National Assembly of Pakistan
Seat distribution ( edit ) In the 14th Assembly , the seats have been allocated among the four provinces , federally - administered area , and capital territory
of Pakistan as follows : Province General Women Total Punjab 148 35 183 Sindh 61 14 75 KPK 35 8 43 Balochistan 14 17 FATA 12 - 12 Federal Capital - See also (
edit ) Speaker of National Assembly Senate of Pakistan Politics of Pakistan Prime Minister of Pakistan Constitution of Pakistan President of Pakistan Supreme
Court of Pakistan Pakistan Bar Council Punjab Bar Council Supreme Court Bar Association of Pakistan List of Pakistan National Assembly Seats List of provincial
governments of Pakistan showing provincial assemblies Notes ( edit ) ^ Jump up to : `` PML - N 's Ayaz Sadiq elected Speaker , Murtaza Abbasi Deputy Speaker in
NA '' . Dawn News . 3 June 2013 . Retrieved 6 June 2013 . Jump up ^ `` PPP 's Khursheed Shah declared leader of opposition in NA '' . Dawn News . 7 June 2013 .
Retrieved 7 June 2013 .
</item 8>

<item 9>
National Assembly of Pakistan
( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP ( 3 ) ANP ( 2 ) PML -- Q ( 2 ) AJIP ( 1 ) AML ( 1 ) APML ( 1 ) BNP ( 1 ) PML -- Z ( 1 ) QWP ( 1 ) Ind ( 10 ) Elections Voting
system Mixed member majoritarian ( First past the post for most seats , 60 seats reserved for women and 10 seats reserved for religious minorities by
proportional representation ) Last election 11 May 2013 Meeting place Parliament House , Islamabad Website www.na.gov.pk The Pakistani National Assembly ( Urdu
: قومی اسمبلئ پاکستان ‬ ‎ -- Qaumī Asimbli'e Pākistān ) ; is the lower house of the bicameral Majlis - e-Shura , which also comprises the President of Pakistan
and Senate ( upper house ) . The National Assembly and the Senate both convene at Parliament House in Islamabad .
</item 9>

<item 10>
National Assembly of Pakistan
The constitution also details a number of disqualifications in Article 63 , which include mental instability , insolvency , criminal conviction and accepting
dual - citizenship or relinquishing their Pakistani nationality , among others . Furthermore , an individual would stand disqualified if he or she is found to
have opposed Pakistan 's ideology or worked against the integrity of the country , after its establishment in 1947 . Tenure ( edit ) The National Assembly is
elected for a five - year term on the basis of adult franchise and one person , one vote . The tenure of a Member of the National Assembly is for the duration
of the House , or sooner , in case the Member dies or resigns . The tenure of the National Assembly also comes to an end if dissolved on the advice of the Prime
Minister or by the President in his discretion under the Constitution . Under the 1973 Constitution , a member of Parliament may not hold the office of the
Prime Minister more than twice . In the 1990s , Benazir Bhutto and Nawaz Shareef proposed a bill to amend the 1973 constitution to allow a Member to serve a
third term as Prime Minister .
</item 10>

<item 11>
National Assembly of Pakistan
Pakistani general election , 2013 ( for the 14th National Assembly ) was held on May 11 , 2013 . Members of 14th National Assembly took oath on June 1 , 2013 .
Contents ( hide ) 1 History 2 Powers 3 Members of National Assembly 3.1 Qualifications 3.2 Tenure 4 Speaker and Deputy Speaker 5 Sessions 6 Procedure 6.1
Constitutional role 6.2 Legislative procedures 7 Leaders 7.1 Leader of the House 7.2 Leader of the Opposition 8 Committees 9 Composition and elections 10 2013
election 10.1 Results of the Pakistani general election , 2013 11 Dissolution 12 Seat distribution 13 See also 14 Notes 15 External links History ( edit )
Pakistan This article is part of a series on the politics and government of Pakistan Constitution Parliament ( show ) Senate Chairman : Raza Rabbani Deputy
Chairman : Abdul Ghafoor Haideri National Assembly Speaker : Sardar A. Sadiq Deputy Speaker : Murtaza Javed Abbasi Government ( show ) President ( list )
Mamnoon Hussain Prime Minister ( list )
</item 11>

<item 12>
National Assembly of Pakistan
Area - XII ) NA - 48 ( Islamabad - I ) NA - 49 ( Islamabad - II ) National Assembly constituencies from the Punjab ( NA - 50 to NA - 197 ) NA - 50 ( Rawalpindi
- I ) NA - 51 ( Rawalpindi - II ) NA - 52 ( Rawalpindi - III ) NA - 53 ( Rawalpindi - IV ) NA - 54 ( Rawalpindi - V ) NA - 55 ( Rawalpindi - VI ) NA - 56 (
Rawalpindi - VII ) NA - 57 ( Attock - I ) NA - 58 ( Attock - II ) NA - 59 ( Attock - III ) NA - 60 ( Chakwal - I ) NA - 61 ( Chakwal - II ) NA - 62 ( Jhelum - I
) NA - 63 ( Jhelum - II ) NA - 64 ( Sargodha - I ) NA - 65 ( Sargodha - II ) NA - 66 ( Sargodha - III ) NA - 67 ( Sargodha - IV ) NA
</item 12>

<item 13>
National Assembly of Pakistan
( Awaran - cum - Lasbela ) NA - 271 ( Kharan - cum - Panjgur ) NA - 272 ( Kech - cum - Gwadar ) Election Commission of Pakistan Lower houses of national
legislatures Federal Argentina Australia Austria Belgium Bosnia and Herzegovina Brazil Canada Ethiopia Germany India Malaysia Mexico Nepal Nigeria Pakistan
Russia Somalia South Sudan Sudan Switzerland United States Unitary Afghanistan Algeria Antigua and Barbuda Bahamas Bahrain Barbados Belarus Belize Bhutan
Bolivia Burundi Cambodia Cameroon Central African Republic Chile Colombia Democratic Republic of the Congo Republic of the Congo Czech Republic Dominican
Republic Equatorial Guinea France Gabon Grenada Haiti Indonesia Ireland Italy Ivory Coast Jamaica Japan Jordan Kazakhstan Kenya Lesotho Liberia Madagascar
Mauritania Morocco Myanmar Namibia Netherlands New Zealand Oman Palau Paraguay Philippines Poland Romania Rwanda Saint Lucia Slovenia South Africa Spain
Swaziland Tajikistan Trinidad and Tobago United Kingdom Uruguay Uzbekistan Zimbabwe Dependent and other territories American Samoa Bermuda Isle of Man Northern
Mariana Islands Puerto Rico Non-UN states Somaliland Related Bicameralism Unicameralism List of legislatures by country National upper houses National bicameral
legislatures National unicameral legislatures ISNI : 0000 0004
</item 13>

<item 14>
National Assembly of Pakistan
- II ) NA - 106 ( Gujrat - III ) NA - 107 ( Gujrat - IV ) NA - 108 ( M.B. Din - I ) NA - 109 ( M.B. Din - II ) NA - 110 ( Sialkot - I ) NA - 111 ( Sialkot - II
) NA - 112 ( Sialkot - III ) NA - 113 ( Sialkot - IV ) NA - 114 ( Sialkot - V ) NA - 115 ( Narowal - I ) NA - 116 ( Narowal - II ) NA - 117 ( Narowal - III ) NA
- 118 ( Lahore - I ) NA - 119 ( Lahore - II ) NA - 120 ( Lahore - III ) NA - 121 ( Lahore - IV ) NA - 122 ( Lahore - V ) NA - 123 ( Lahore - VI ) NA - 124 (
Lahore - VII ) NA - 125 ( Lahore - VIII ) NA - 126 ( Lahore - IX ) NA - 127 ( Lahore - X ) NA - 128 ( Lahore - XI ) NA - 129
</item 14>

<item 15>
National Assembly of Pakistan
National Assembly of Pakistan - wikipedia National Assembly of Pakistan Jump to : navigation , search For List of MNAs elected in Pakistani general election ,
2013 , see List of MNAs elected in Pakistani general election , 2013 . National Assembly of Pakistan قومی اسمبلئ پاکستان ‬ 14th National Assembly of Pakistan
Type Type Lower house of the Parliament of Pakistan Leadership Speaker Ayaz Sadiq ( PML - N ) Since 9 November 2015 Deputy Speaker Javed Abbasi ( PML - N )
Since 3 June 2013 Leader of House Shahid Khaqan Abbasi ( PML - N ) Since 1 August 2017 Leader of Opposition Khurshid Shah ( PPP ) Since 7 June 2013 Structure
Seats 332 ( 3 vacant ) Political groups Government Coalition ( 209 ) PML -- N ( 188 ) JUI -- F ( 13 ) PML -- F ( 5 ) NPP ( 2 ) NP ( 1 ) Opposition ( 130 ) PPP (
47 ) PTI ( 32 ) MQM ( 24 ) JI ( 4 ) PkMAP (
</item 15>

<item 16>
National Assembly of Pakistan
631 0.47 % 0 9 National Peoples Party 197,829 0.44 % 0 10 Pakistan Muslim League ( Q ) 1,409,905 3.11 % 0 0 11 Awami National Party 453,057 1.00 % 0 0 12 Qaumi
Watan Party ( Sherpao ) 46,574 0.10 % 0 0 13 Pakistan Muslim League ( Z ) 128,510 0.28 % 0 0 14 National Party 61,148 0.13 % 0 0 15 Awami Muslim League Pakistan
93,046 0.20 % 0 0 16 Awami Jamhuri Ittehad Pakistan 71,175 0.16 % 0 0 17 Balochistan National Party 63,979 0.14 % 0 0 18 All Pakistan Muslim League 54,231 0.12
% 0 0 19 Independents 5,880,658 12.96 % 27 8 0 0 8 Total 45,388,
</item 16>

<item 17>
National Assembly of Pakistan
- II ) NA - 228 ( Mirpurkhas - III ) NA - 229 ( Tharparkar - I ) NA - 230 ( Tharparkar - II ) NA - 231 ( Dadu - I ) NA - 232 ( Dadu - II ) NA - 233 ( Dadu - III
) NA - 234 ( Sanghar - I ) NA - 235 ( Sanghar - II ) NA - 236 ( Sanghar - III ) NA - 237 ( Thatta - I ) NA - 238 ( Thatta - II ) NA - 239 ( Karachi - I ) NA -
240 ( Karachi - II ) NA - 241 ( Karachi - III ) NA - 242 ( Karachi - IV ) NA - 243 ( Karachi - V ) NA - 244 ( Karachi - VI ) NA - 245 ( Karachi - VII ) NA - 246
( Karachi - VIII ) NA - 247 ( Karachi - IX ) NA - 248 ( Karachi - X ) NA - 249 ( Karachi - XI ) NA - 250 ( Karachi - XII ) NA - 251 ( Karachi - XIII ) NA - 252
( Karachi - XIV ) NA - 253 (
</item 17>

<item 18>
National Assembly of Pakistan
The committees have also been empowered to invite or summon before it any member or any other person having a special interest in relation to any matter under
its consideration and may hear expert evidence and hold public hearing . Composition and elections ( edit ) The composition of the National Assembly is
specified in Article 51 of the Constitution of Pakistan . There are a total of 332 seats in the National Assembly . Of these , 272 are filled by direct
elections . In addition , the Pakistani Constitution reserves 10 seats for religious minorities and 60 seats for women , to be filled by proportional
representation among parties with more than 5 % of the vote . As of 2006 , there are 72 women members in the Assembly . Members of the National Assembly are
elected by the people in competitive multi-party elections , to be held at most five years apart on universal adult franchise . To be a member of electoral
college , according to Article 62 of the Constitution , candidates must be citizens of Pakistan and not less than 18 years of age . 2013 election ( edit ) Main
article : Pakistani general election , 2013 Results of the Pakistani general election ,
</item 18>

<item 19>
National Assembly of Pakistan
96 % 27 8 0 0 8 Total 45,388,404 100 % 266 266 60 10 336 Withheld : NA - 103 , NA - 237 ; Postponed : NA - 38 ; Re-poll ordered : NA - 46 ; Terminated : NA - 83
, NA - 254 Source : Detailed Results General Elections - 2013 , Reserve Seats Women , Reserve Seats Minorities Dissolution ( edit ) National Assembly can be
dissolved at the initiative of the Prime Minister . If dissolved , new elections are conducted for the Assembly . Article 58 of the Constitution of Pakistan
deals with the dissolution of the Assembly : 58 . Dissolution of the National Assembly : ( 1 ) The President shall dissolve the National Assembly if so advised
by the Prime Minister ; and the National Assembly shall , unless sooner dissolved , stand dissolved at the expiration of forty - eight hours after the Prime
Minister has so advised .
</item 19>

<item 20>
National Assembly of Pakistan
The National Assembly and the Senate both convene at Parliament House in Islamabad . The National Assembly is a democratically elected body consisting of a
total of 332 members who are referred to as Members of the National Assembly ( MNAs ) , of which 272 are directly elected members and 70 reserved seats for
women and religious minorities . A political party must secure 172 seats to obtain and preserve a majority . Members are elected through the first - past - the
- post system under universal adult suffrage , representing electoral districts known as National Assembly constituencies . According to the constitution , the
70 seats reserved for women and religious minorities are allocated to the political parties according to their proportional representation . Each National
Assembly is formed for a five - year term , commencing from the date of the first sitting , after which it is automatically dissolved . Currently the National
Assembly can not be dissolved by the President of Pakistan , it is dissolved by the Prime Minister of Pakistan . Election for 13th National Assembly was held on
18 February 2008 . On March 17 , 2013 13th National Assembly was dissolved on completion of its five - year term under Article 52 of the Constitution .
</item 20>
=== END ITEM id=588b4d2f7523e56f ===
