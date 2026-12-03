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

=== ITEM id=dccc7963a2a6e440 ===
Gold sentences and facts:
Sentence 0: Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions, defeating Eric Butorac and Jean-Julien Rojer in the final.
  Fact 0.0: Andy Murray and Jamie Murray were the defending champions.
  Fact 0.1: Andy Murray and Jamie Murray decided to participate at Basel instead of defending their title there.
  Fact 0.2: Bob Bryan and Mike Bryan became the new champions.
  Fact 0.3: Bob Bryan and Mike Bryan defeated Eric Butorac and Jean-Julien Rojer in the final.
Sentence 1: Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray. Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
  Fact 1.0: Novak Djokovic was the two-time defending champion in the Gentlemen's Singles.
  Fact 1.1: Novak Djokovic lost in the third round to Sam Querrey.
  Fact 1.2: Djokovic's loss to Sam Querrey ended a 30-match winning streak in Grand Slams.
  Fact 1.3: Djokovic's loss to Sam Querrey ended his hopes of becoming the first man to achieve the golden calendar slam.
  Fact 1.4: The Gentlemen's Singles title was won by Andy Murray.
  Fact 1.5: Serena Williams successfully defended her Ladies' Singles title.
  Fact 1.6: Serena Williams equaled Steffi Graf's Open Era record of 22 major singles titles.

Retrieved items:
<item 1>
2018 French Open – Men's Singles
Men's Singles 2018 French Open Champion Rafael Nadal Runner - up Dominic Thiem Final score 6 -- 4, 6 -- 3, 6 -- 2 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2017 French Open 2019 →
</item 1>

<item 2>
2017 Wimbledon Championships – Men's Singles
Men's Singles 2017 Wimbledon Championships Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 3, 6 -- 1, 6 -- 4 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women seniors WC Doubles men women ← 2016 Wimbledon Championships
2018 →
</item 2>

<item 3>
2016 Wimbledon Championships
Novak Djokovic was the two - time defending champion in the Gentlemen's Singles, but he lost in the third round to Sam Querrey, ending a 30 - match winning
streak in Grand Slams and Djokovic's hopes of becoming the first man to achieve the golden calendar slam. The Gentlemen's Singles title was won by Andy Murray.
Serena Williams successfully defended her Ladies' Singles title and equaled Steffi Graf's Open Era record of 22 major singles titles.
</item 3>

<item 4>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him/her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top-ranked amateur players; professional players were prohibited from participating. This changed with the advent of the open era in
1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia Wade
in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 4>

<item 5>
2017 Australian Open – Men's Singles
Men's Singles 2017 Australian Open Champion Roger Federer Runner - up Rafael Nadal Final score 6 -- 4, 3 -- 6, 6 -- 1, 3 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2016 Australian Open 2018 →
</item 5>

<item 6>
2018 Wimbledon Championships
2018 Wimbledon Championships Date 2 -- 15 July Edition 132nd Grand Slam (ITF) Draw 128S / 64D / 48XD Prize money £34,000,000 Surface Grass Location Church Road
SW19, Wimbledon, London,
</item 6>

<item 7>
2011 Valencia Open 500 – Doubles
Andy Murray and Jamie Murray were the defending champions but decided to participate at Basel instead. The brothers Bob and Mike Bryan became the new champions,
defeating Eric Butorac and Jean-Julien Rojer in the final.
</item 7>

<item 8>
Roger Federer
Federer has won a record eight Wimbledon titles, a joint - record six Australian Open titles, a record five consecutive US Open titles, and one French Open
title. He is one of eight men to have captured a career Grand Slam. Federer has reached a record 30 men's singles Grand Slam finals, including 10 in a row from
the 2005 Wimbledon Championships to the 2007 US Open. He reached the semifinals at 23 consecutive Grand Slam tournaments, from the 2004 Wimbledon Championships
through to the 2010 Australian Open. Federer has also won a record six ATP Finals, 27 ATP World Tour Masters 1000 titles, and a record 20 ATP World Tour 500
titles. Given these achievements, many players and analysts consider Federer the greatest tennis player of all time.
</item 8>

<item 9>
2015 Wimbledon Championships
The 2015 Wimbledon Championships was a Grand Slam tennis tournament which took place at the All England Lawn Tennis and Croquet Club in Wimbledon, London,
United Kingdom, from 29 June to 12 July 2015.
</item 9>

<item 10>
2011 Wimbledon Championships
The 2011 Wimbledon Championships was a tennis tournament played on grass courts at the All England Lawn Tennis and Croquet Club in Wimbledon, London in England.
It was the 125th edition of the Wimbledon Championships and were held from 20 June to 3 July 2011. It was the third Grand Slam tennis event of the year and was
part of the ATP World Tour, the WTA Tour, the ITF Junior Tour and the NEC Tour. The championships were organised by the All England Lawn Tennis and Croquet Club
and the International Tennis Federation.
</item 10>

<item 11>
2015 Wimbledon Championships
Serena Williams won her sixth Wimbledon and 21st major title, defeating first - time finalist Garbiñe Muguruza in the final, 6 -- 4, 6 -- 4. She also achieved
her second non-calendar year Grand Slam after winning the 2014 US Open, 2015 Australian Open and 2015 French Open. With this win, Williams also became the
oldest woman to win a Grand Slam singles title in the Open Era at 33 years and 289 days old by 26 days, beating Martina Navratilova, who won the 1990 Wimbledon
Championships at 33 years and 263 days old.
</item 11>

<item 12>
The Championships, Wimbledon
In 1884, the club added Ladies' Singles and Gentlemen's Doubles competitions. Ladies' Doubles and Mixed Doubles events were added in 1913. Until 1922, the
reigning champion had to play only in the final, against whomever had won through to challenge him / her. As with the other three Major or Grand Slam events,
Wimbledon was contested by top - ranked amateur players, professional players were prohibited from participating. This changed with the advent of the open era
in 1968. No British man won the singles event at Wimbledon between Fred Perry in 1936 and Andy Murray in 2013, while no British woman has won since Virginia
Wade in 1977, although Annabel Croft and Laura Robson won the Girls' Championship in 1984 and 2008 respectively. The Championship was first televised in 1937.
</item 12>

<item 13>
2017 US Open – Women's Singles
Women's Singles 2017 US Open Champion Sloane Stephens Runner - up Madison Keys Final score 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events Singles
men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2016 US Open 2018 →
</item 13>

<item 14>
2018 Wimbledon Championships
000,000 Surface Grass Location Church Road SW19, Wimbledon, London, United Kingdom Venue All England Lawn Tennis and Croquet Club Champions Men's Singles Novak
Djokovic Women's Singles Angelique Kerber Men's Doubles Mike Bryan / Jack Sock Women's Doubles Barbora Krejčíková / Kateřina Siniaková Mixed Doubles Alexander
Peya / Nicole Melichar Boys' Singles Tseng Chun - hsin Girls' Singles Iga Świątek Boys' Doubles Yankı Erel / Otto Virtanen Girls' Doubles Wang Xinyu / Wang Xiyu
Gentlemen's Invitation Doubles Tommy Haas / Mark Philippoussis Ladies' Invitation Doubles Kim Clijsters / Rennae Stubbs Senior Gentlemen's Invitation Doubles
Jonas Björkman / Todd Woodbridge Wheelchair Men's Singles Stefan Olsson Wheelchair Women's Singles Diede de Groot Wheelchair Men's Doubles Alfie Hewett / Gordon
Reid Wheelchair Women's Doubles Diede de Groot / Yui Kamiji Wheelchair Quad Doubles Andrew Lapthorne / David Wagner ← 2017 Wimbledon Championships 2019 →
</item 14>

<item 15>
2012 US Open – Men's singles final
The 2012 US Open Men's Singles final was the championship tennis match of the Men's Singles tournament at the 2012 US Open. In the final, Andy Murray defeated
defending champion Novak Djokovic 7 -- 6, 7 -- 5, 2 -- 6, 3 -- 6, 6 -- 2 to win the match. It was the equal - longest US Open men's final in history, lasting 4
hours and 54 minutes (equalling the 1988 US Open final played by Ivan Lendl and Mats Wilander), and the equal second - longest men's final in the Open era, only
behind the 2012 Australian Open final. By winning the 2012 US Open, Murray became the first British man since Fred Perry in 1936 to win a Grand Slam singles
title, and the first British man in the Open Era to do so. The match is a significant part of the rivalry between the two players. This match also marked a
milestone for Murray, as it was his 100th match win at a grand slam tournament.
</item 15>

<item 16>
2018 US Open – Men's Singles
Men's Singles 2018 US Open Champion Novak Djokovic Runner - up Juan Martín del Potro Final score 6 -- 3, 7 -- 6, 6 -- 3 Details Draw 128 (16 Q / 8 WC) Seeds 32
Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ← 2017 US
Open 2019 →
</item 16>

<item 17>
2015 Australian Open – Men's Singles
Men's Singles 2015 Australian Open Champion Novak Djokovic Runner - up Andy Murray Final score 7 -- 6, 6 -- 7, 6 -- 3, 6 -- 0 Details Draw 128 (16 Q / 8 WC)
Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad ←
2014 Australian Open 2016 →
</item 17>

<item 18>
2018 Australian Open – Men's Singles
Men's Singles 2018 Australian Open Champion Roger Federer Runner - up Marin Čilić Final score 6 -- 2, 6 -- 7, 6 -- 3, 3 -- 6, 6 -- 1 Details Draw 128 (16 Q / 8
WC) Seeds 32 Events Singles men women boys girls Doubles men women mixed boys girls Legends men women mixed WC Singles men women quad WC Doubles men women quad
← 2017 Australian Open 2019 →
</item 18>

<item 19>
2017 Wimbledon Championships – Men's Singles
Roger Federer achieved his record eighth Wimbledon and 19th Grand Slam men's singles title, defeating Marin Čilić in the final, 6 -- 3, 6 -- 1, 6 -- 4. Federer
thus became the only male player to win the Wimbledon singles title eight times, as well as only the second man in the Open era, after Björn Borg in 1976, to
win Wimbledon without losing a set. This was Federer's 70th appearance at a Grand Slam, tying the record for male players and a record - breaking 11th men's
singles final at the same Grand Slam tournament. In addition, by virtue of his third - round win over Mischa Zverev, Federer won his 317th Grand Slam singles
match, surpassing Serena Williams' record of 316 match wins and giving him the all - time record for the most Grand Slam singles wins by any player, male or
female. The tournament marked the fifth time that Nadal and Federer won the French Open and Wimbledon respectively in the same year.
</item 19>

<item 20>
2017 French Open – Men's Singles
Men's Singles 2017 French Open Champion Rafael Nadal Runner - up Stan Wawrinka Final score 6 -- 2, 6 -- 3, 6 -- 1 Details Draw 128 (16 Q / 8 WC) Seeds 32 Events
Singles men women boys girls Doubles men women mixed boys girls Legends − 45 45 + women WC Singles men women WC Doubles men women ← 2016 French Open 2018 →
</item 20>
=== END ITEM id=dccc7963a2a6e440 ===

=== ITEM id=0cb26a4a2493b50b ===
Gold sentences and facts:
Sentence 0: Casa Loma (Spanish for ``Hill House '') is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada, that is now a historic house museum and landmark. It was constructed from 1911 to 1914 as a residence for financier Sir Henry Pellatt. The architect was E. J. Lennox, who designed several other city landmarks. Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
  Fact 0.0: Casa Loma means 'Hill House' in Spanish.
  Fact 0.1: Casa Loma is a Gothic Revival style mansion and garden in midtown Toronto, Ontario, Canada.
  Fact 0.2: Casa Loma is now a historic house museum.
  Fact 0.3: Casa Loma is now a landmark.
  Fact 0.4: Casa Loma was constructed from 1911 to 1914.
  Fact 0.5: Casa Loma was built as a residence for financier Sir Henry Pellatt.
  Fact 0.6: The architect of Casa Loma was E. J. Lennox.
  Fact 0.7: E. J. Lennox designed several other city landmarks.
  Fact 0.8: Casa Loma sits at an elevation of 140 metres (460 ft) above sea level.
Sentence 1: Harmony is the sixth studio album by Canadian singer-songwriter Serena Ryder. The album was released on November 27, 2012 in Canada, and on August 27, 2013 in the USA. A French edition featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013. It received three Juno Award Nominations in 2013, winning Adult Alternative Album with five more (pending) nominations the following year including Album of the Year.
  Fact 1.0: Harmony is the sixth studio album by Serena Ryder.
  Fact 1.1: Serena Ryder is a Canadian singer-songwriter.
  Fact 1.2: Harmony was released on November 27, 2012 in Canada.
  Fact 1.3: Harmony was released on August 27, 2013 in the USA.
  Fact 1.4: A French edition of Harmony featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013.
  Fact 1.5: Harmony received three Juno Award nominations in 2013.
  Fact 1.6: Harmony won the Adult Alternative Album Juno Award in 2013.
  Fact 1.7: Harmony received five more (pending) nominations the following year, in 2014.
  Fact 1.8: The five pending nominations for Harmony the following year included Album of the Year.
Sentence 2: Sekou Lumumba is a Canadian musician, based in Toronto, who has been drummer for such artists and groups as The Illegal Jazz Poets, Thornley, Edwin & the Pressure, Goodbye Glory, Ivana Santilli, Kardinal Offishall, Serena Ryder, 24-7 Spyz and Bedouin Soundclash.
  Fact 2.0: Sekou Lumumba is a Canadian musician.
  Fact 2.1: Sekou Lumumba is based in Toronto.
  Fact 2.2: Sekou Lumumba has been a drummer for The Illegal Jazz Poets.
  Fact 2.3: Sekou Lumumba has been a drummer for Thornley.
  Fact 2.4: Sekou Lumumba has been a drummer for Edwin & the Pressure.
  Fact 2.5: Sekou Lumumba has been a drummer for Goodbye Glory.
  Fact 2.6: Sekou Lumumba has been a drummer for Ivana Santilli.
  Fact 2.7: Sekou Lumumba has been a drummer for Kardinal Offishall.
  Fact 2.8: Sekou Lumumba has been a drummer for Serena Ryder.
  Fact 2.9: Sekou Lumumba has been a drummer for 24-7 Spyz.
  Fact 2.10: Sekou Lumumba has been a drummer for Bedouin Soundclash.

Retrieved items:
<item 1>
Pythian Castle Lodge
The Pythian Castle Lodge, also known as Crystal Palace, in Milwaukee, Wisconsin, United States, was built in 1927. It was listed on the National Register of
Historic Places in 1988.
</item 1>

<item 2>
Erin Pitt
Pitt was born in Hamilton, Ontario, one of six siblings. She has two sisters and three brothers. She has attended the Hamilton Academy of Performing Arts, where
she studies acting, singing and dancing, and has performed with the Hamilton City Ballet.
</item 2>

<item 3>
Terringzean Castle, East Ayrshire
Terringzean Castle, also Taringzean, pronounced 'Tringan', is a Category B listed castle ruin lying above the River Lugar and the Terringzean Holm in the
policies of Dumfries House, Parish of Cumnock, Scotland. The name Craufordstone or Craufurdstoun, has also been used, echoing that it and these lands originally
belonged to the Crawfords, as did Lefnoreis Castle or Lochnorris Castle which once stood near the site of the Dumfries House stables.
</item 3>

<item 4>
Harmony Point
Harmony Point is a point which lies close west of Harmony Cove and forms the western extremity of Nelson Island, in the South Shetland Islands of Antarctica. It
was charted in 1935 by Discovery Investigations personnel on the "Discovery II", and named from association with Harmony Cove.
</item 4>

<item 5>
Bluebeard's Castle
Bluebeard's Castle (; literally: "The Blue-Bearded Duke's Castle") is a one-act expressionist opera by Hungarian composer Béla Bartók. The libretto was written
by Béla Balázs, a poet and friend of the composer, and is written in Hungarian, based on the French literary tale "La Barbe bleue" by Charles Perrault. The
opera lasts only a little over an hour and there are only two singing characters onstage: Bluebeard (), and his new wife Judith (); the two have just eloped and
Judith is coming home to Bluebeard's castle for the first time.
</item 5>

<item 6>
Harmony (Serena Ryder album)
Harmony is the sixth studio album by Canadian singer-songwriter Serena Ryder. The album was released on November 27, 2012 in Canada, and on August 27, 2013 in
the USA. A French edition featuring bilingual versions of two songs was released for the Quebec market on September 24, 2013. It received three Juno Award
Nominations in 2013, winning Adult Alternative Album with five more (pending) nominations the following year including Album of the Year.
</item 6>

<item 7>
Ben Castle
Ben Castle (born 1973) is a British jazz musician, the younger son of television presenter and entertainer Roy Castle (1932–1994) and his wife Fiona (born
1940). He placed first in the Jazz category of the 2003 International Songwriting Competition with his song "The Heckler".
</item 7>

<item 8>
Gavin Bradley
Gavin Bradley is an award-winning Canadian singer-songwriter and producer based in Toronto who has worked with artists like Nelly Furtado, Tori Amos and Jane
Siberry. Fusing acoustic and electronic elements, his work is identifiable for its signature "warm" piano sound and live strings mixed with filtered
synthesizers and other electronic manipulations . Besides production, Bradley is a solo recording artist. His debut album 'Deep Freeze' was released on UMI
Records in 2006.
</item 8>

<item 9>
Fonthill (house)
Fonthill, also known as Fonthill Castle, was the home of the American archeologist and tile maker Henry Chapman Mercer, in Doylestown, Pennsylvania.
</item 9>

<item 10>
Born a Lion
Born A Lion is the debut album by Canadian rock band Danko Jones. The album debuted at #51 on the Canadian Albums Chart.
</item 10>
=== END ITEM id=0cb26a4a2493b50b ===

=== ITEM id=b5bf9bd1b08f7f04 ===
Gold sentences and facts:
Sentence 0: Democratic Republic of Timor - Leste Repúblika Demokrátika Timór Lorosa'e (Tetum) República Democrática de Timor - Leste (Portuguese) Flag Coat of arms Motto: Unidade, Acção, Progresso (Portuguese) Unidade, Asaun, Progresu (Tetum) (English: ``Unity, Action, Progress '') Anthem: Pátria (Portuguese) (English:`` Fatherland'') Capital and largest city Dili 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Coordinates: 8 ° 20 ′ S 125 ° 20 ′ E ﻿ / ﻿ 8.34 ° S 125.34 ° E ﻿ / - 8.34; 125.34 Official languages Tetum Portuguese National languages 15 languages (show) Atauru Baikeno Bekais Bunak Fataluku Galoli Habun Idalaka Kawaimina Kemak Makalero Makasae Makuva Mambai Tokodede Religion (2010) 96.9% Roman Catholic 3.1% other religions Demonym East Timorese Timorese Maubere (informal) Government Unitary semi-presidential constitutional republic President Francisco Guterres Prime Minister Mari Alkatiri Legislature National Parliament Formation Portuguese Timor 16th century Independence declared 28 November 1975 Annexation by Indonesia 17 July 1976 Administered by UNTAET 25 October 1999 Independence restored 20 May 2002 Area Total 15,410 km (5,950 sq mi) (154th) Water (%) negligible Population 2015 census 1,167,242 Density 78 / km (202.0 / sq mi) GDP (PPP) 2017 estimate Total $4.567 billion Per capita $5,479 (148th) GDP (nominal) 2014 estimate Total $2.498 billion Per capita $3,330 HDI (2015) 0.605 medium 133rd Currency United States Dollar (USD) Time zone (UTC + 9) Drives on the left Calling code + 670 ISO 3166 code TL Internet TLD. tl Website timor-leste.gov.tl Fifteen further ``national languages ''are recognised by the Constitution. Centavo coins also used.. tp has been phased out.
  Fact 0.0: The Democratic Republic of Timor-Leste has the Tetum name Repúblika Demokrátika Timór Lorosa'e.
  Fact 0.1: The Democratic Republic of Timor-Leste has the Portuguese name República Democrática de Timor-Leste.
  Fact 0.2: The motto is Unidade, Acção, Progresso (Portuguese), meaning 'Unity, Action, Progress' in English.
  Fact 0.3: The motto is Unidade, Asaun, Progresu (Tetum).
  Fact 0.4: The anthem is Pátria (Portuguese), meaning 'Fatherland' in English.
  Fact 0.5: The capital and largest city is Dili.
  Fact 0.6: Dili's coordinates are 8°20′S 125°20′E (8.34°S 125.34°E).
  Fact 0.7: The official languages are Tetum and Portuguese.
  Fact 0.8: The national languages include Atauru, Baikeno, Bekais, Bunak, Fataluku, Galoli, Habun, Idalaka, Kawaimina, Kemak, Makalero, Makasae, Makuva, Mambai and Tokodede.
  Fact 0.9: In 2010, 96.9% of the population were Roman Catholic.
  Fact 0.10: In 2010, 3.1% of the population followed other religions.
  Fact 0.11: The demonym is East Timorese or Timorese.
  Fact 0.12: The informal demonym is Maubere.
  Fact 0.13: The government is a unitary semi-presidential constitutional republic.
  Fact 0.14: The President is Francisco Guterres.
  Fact 0.15: The Prime Minister is Mari Alkatiri.
  Fact 0.16: The legislature is the National Parliament.
  Fact 0.17: The state was formed from Portuguese Timor in the 16th century.
  Fact 0.18: Independence was declared on 28 November 1975.
  Fact 0.19: Annexation by Indonesia occurred on 17 July 1976.
  Fact 0.20: Administration by UNTAET began on 25 October 1999.
  Fact 0.21: Independence was restored on 20 May 2002.
  Fact 0.22: The total area is 15,410 km² (5,950 sq mi), ranked 154th.
  Fact 0.23: The water percentage is negligible.
  Fact 0.24: The 2015 census population was 1,167,242.
  Fact 0.25: The 2015 population density was 78/km² (202.0/sq mi).
  Fact 0.26: The 2017 estimated total GDP (PPP) was $4.567 billion.
  Fact 0.27: The 2017 estimated GDP (PPP) per capita was $5,479, ranked 148th.
  Fact 0.28: The 2014 estimated total nominal GDP was $2.498 billion.
  Fact 0.29: The 2014 estimated nominal GDP per capita was $3,330.
  Fact 0.30: The HDI in 2015 was 0.605, medium, ranked 133rd.
  Fact 0.31: The currency is the United States Dollar (USD).
  Fact 0.32: The time zone is UTC+9.
  Fact 0.33: The country drives on the left.
  Fact 0.34: The calling code is +670.
  Fact 0.35: The ISO 3166 code is TL.
  Fact 0.36: The internet TLD is .tl.
  Fact 0.37: The website is timor-leste.gov.tl.
  Fact 0.38: Fifteen further 'national languages' are recognised by the Constitution.
  Fact 0.39: Centavo coins are also used.
  Fact 0.40: .tp has been phased out.
Sentence 1: Kotamadya is an obsolete term for governmental unit in Indonesia, equivalent to a town (chartered community). Now people use the term "kota" (city) to represent the same governmental unit. However a "kota" in Indonesia isn't simply a city, it is independent of and the same level as Regency (Indonesia), to be distinguished from other communities lie under the jurisdiction of a regency. A kotamadya is led by a walikotamadya. The term "madya" roughly means middle. The word Kota is derived from Sanskrit/Pali word kota meaning 'fort'.
  Fact 1.0: Kotamadya is an obsolete term for a governmental unit in Indonesia, equivalent to a town (chartered community).
  Fact 1.1: People now use the term "kota" (city) to represent the same governmental unit.
  Fact 1.2: A "kota" in Indonesia isn't simply a city.
  Fact 1.3: A "kota" is independent of and at the same level as a Regency (Indonesia).
  Fact 1.4: A "kota" is to be distinguished from other communities under the jurisdiction of a regency.
  Fact 1.5: A kotamadya is led by a walikotamadya.
  Fact 1.6: The term "madya" roughly means middle.
  Fact 1.7: The word Kota is derived from the Sanskrit/Pali word kota meaning 'fort'.
Sentence 2: The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August 2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July 15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth commission to be bilateral.
  Fact 2.0: The Indonesia-Timor Leste Commission on Truth and Friendship was a truth commission.
  Fact 2.1: The commission was established jointly by the governments of Indonesia and East Timor in August 2005.
  Fact 2.2: The commission was officially created to investigate acts of violence around the independence referendum held in East Timor in 1999.
  Fact 2.3: The commission sought to find the "conclusive truth" behind the events.
  Fact 2.4: After private hearings and document reviews, the commission handed in its final report on July 15, 2008.
  Fact 2.5: The commission gave its final report to the presidents of both nations.
  Fact 2.6: Indonesian President Susilo Bambang Yudhoyono fully endorsed the report.
  Fact 2.7: The report provided the first acknowledgement by the government of Indonesia of the human rights violations committed by state institutions in Timor.
  Fact 2.8: The commission is notable for being the first modern truth commission to be bilateral.

Retrieved items:
<item 1>
Karnataka State Human Rights Commission
The Karnataka State Human Rights Commission was formally constituted by the Government order No. LAW 20 LAG 05 dated 28 June 2005. However, the present
chairperson and members were appointed by the Governor of Karnataka vide notification No. LAW 17 HRC 2005 Dt. 23.07. 2007 & 28.07. 2007
</item 1>

<item 2>
Guinea-Bissau
On the evening of 12 April 2012, members of the country's military staged a coup d'état and arrested the interim president and a leading presidential candidate.
Former vice chief of staff, General Mamadu Ture Kuruma, assumed control of the country in the transitional period and started negotiations with opposition
parties.
</item 2>

<item 3>
Indonesia–Timor Leste Commission of Truth and Friendship
The Indonesia–Timor Leste Commission on Truth and Friendship was a truth commission established jointly by the governments of Indonesia and East Timor in August
2005. The commission was officially created to investigate acts of violence that occurred around the independence referendum held in East Timor in 1999 and
sought to find the "conclusive truth" behind the events. After holding private hearings and document reviews, the commission handed in the final report on July
15, 2008 to the presidents of both nations, and was fully endorsed by Indonesian President Susilo Bambang Yudhoyono, providing the first acknowledgement by the
government of Indonesia of the human rights violations committed by state institutions in Timor. The commission is notable for being the first modern truth
commission to be bilateral.
</item 3>

<item 4>
Central African Republic
In the Ubangi-Shari Territorial Assembly election in 1957, MESAN captured 347,000 out of the total 356,000 votes, and won every legislative seat, which led to
Boganda being elected president of the Grand Council of French Equatorial Africa and vice-president of the Ubangi-Shari Government Council. Within a year, he
declared the establishment of the Central African Republic and served as the country's first prime minister. MESAN continued to exist, but its role was limited.
After Boganda's death in a plane crash on 29 March 1959, his cousin, David Dacko, took control of MESAN and became the country's first president after the CAR
had formally received independence from France. Dacko threw out his political rivals, including former Prime Minister and Mouvement d'évolution démocratique de
l'Afrique centrale (MEDAC), leader Abel Goumba, whom he forced into exile in France. With all opposition parties suppressed by November 1962, Dacko declared
MESAN as the official party of the state.
</item 4>

<item 5>
Namibia
The Namibian Constitution adopted in February 1990 incorporated protection for human rights, compensation for state expropriations of private property, an
independent judiciary and an executive presidency (the constituent assembly became the national assembly). The country officially became independent on 21 March
1990. Sam Nujoma was sworn in as the first President of Namibia watched by Nelson Mandela (who had been released from prison the previous month) and
representatives from 147 countries, including 20 heads of state. Walvis Bay was ceded to Namibia in 1994 upon the end of Apartheid in South Africa.[citation
needed]
</item 5>

<item 6>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 6>

<item 7>
Kotamadya
Kotamadya is an obsolete term for governmental unit in Indonesia, equivalent to a town (chartered community). Now people use the term "kota" (city) to represent
the same governmental unit. However a "kota" in Indonesia isn't simply a city, it is independent of and the same level as Regency (Indonesia), to be
distinguished from other communities lie under the jurisdiction of a regency. A kotamadya is led by a walikotamadya. The term "madya" roughly means middle. The
word Kota is derived from Sanskrit/Pali word kota meaning 'fort'.
</item 7>

<item 8>
Kenya
Kenya is a presidential representative democratic republic. The president is both the head of state and head of government, and of a multi-party system.
Executive power is exercised by the government. Legislative power is vested in both the government and the National Assembly and the Senate. The Judiciary is
independent of the executive and the legislature. There was growing concern especially during former president Daniel arap Moi's tenure that the executive was
increasingly meddling with the affairs of the judiciary.Kenya has a high degree of corruption according to Transparency International's Corruption Perception
Index (CPI), a metric which attempts to gauge the prevalence of public sector corruption in various countries. In 2012, the nation placed 139th out of 176 total
countries in the CPI, with a score of 27/100. However, there are several rather significant developments with regards to curbing corruption from the Kenyan
government, for instance, the establishment of a new and independent Ethics and Anti-Corruption Commission (EACC).
</item 8>

<item 9>
Frédéric Bintsamou
In April 2007, Bintsamou signed a peace agreement with the central government in Brazzaville. Under the agreement, Bintsamou was to disband his militia in
exchange for a position as a deputy minister responsible for peace and reparations.
</item 9>

<item 10>
Samoa
After repeated efforts by the Samoan independence movement, the New Zealand Western Samoa Act 1961 of 24 November 1961 granted Samoa independence effective 1
January 1962, upon which the Trusteeship Agreement terminated. Samoa also signed a friendship treaty with New Zealand. Samoa, the first small-island country in
the Pacific to become independent, joined the Commonwealth of Nations on 28 August 1970. While independence was achieved at the beginning of January, Samoa
annually celebrates 1 June as its independence day.
</item 10>
=== END ITEM id=b5bf9bd1b08f7f04 ===

=== ITEM id=95c53cf59db88fa4 ===
Gold sentences and facts:
Sentence 0: On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise of the UN".
  Fact 0.0: On 27 June 1950, two days after the KPA invaded, President Truman dispatched the United States Seventh Fleet to the Taiwan Strait.
  Fact 0.1: Truman dispatched the Seventh Fleet to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC).
  Fact 0.2: The Chinese entered the war three months after 27 June 1950.
  Fact 0.3: On 4 August 1950, with the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea.
  Fact 0.4: Mao would intervene in Korea when the People's Liberation Army's Taiwan invasion force was reorganized into the PLA North East Frontier Force.
  Fact 0.5: China justified its entry into the war as a response to American aggression in the guise of the UN.
Sentence 1: Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires. Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states. It has also been argued that the USSR practiced colonialism as did other imperial powers and was carrying on the old Russian tradition of expansion and control. Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist façade. Moreover, the ideas of imperialism were widely spread in action on the higher levels of government. Non Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of the Russian imperialism and colonialism.
  Fact 1.0: Trotsky and others believed that the revolution could only succeed in Russia as part of a world revolution.
  Fact 1.1: Lenin wrote extensively on the matter.
  Fact 1.2: Lenin famously declared that Imperialism was the highest stage of capitalism.
  Fact 1.3: After Lenin's death, Joseph Stalin established socialism in one country for the Soviet Union.
  Fact 1.4: Stalin's socialism in one country created the model for subsequent inward-looking Stalinist states.
  Fact 1.5: Stalin's socialism in one country purged the early Internationalist elements.
  Fact 1.6: The internationalist tendencies of the early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War.
  Fact 1.7: In the after-Stalin period called the thaw, in the late 1950s, Nikita Khrushchev became the new political leader.
  Fact 1.8: Khrushchev put even more pressure on Soviet-American relations, starting a new wave of anti-imperialist propaganda.
  Fact 1.9: In his speech on the UN conference in 1960, Khrushchev announced the continuation of the war on imperialism.
  Fact 1.10: Khrushchev stated that soon the people of different countries will come together and overthrow their imperialist leaders.
  Fact 1.11: Although the Soviet Union declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
  Fact 1.12: Some scholars hold that the Soviet Union was a hybrid entity containing elements common to both multinational empires and nation states.
  Fact 1.13: It has been argued that the USSR practiced colonialism as did other imperial powers.
  Fact 1.14: It has been argued that the USSR was carrying on the old Russian tradition of expansion and control.
  Fact 1.15: Mao Zedong once argued that the Soviet Union had itself become an imperialist power while maintaining a socialist facade.
  Fact 1.16: The ideas of imperialism were widely spread in action on the higher levels of government.
  Fact 1.17: Non-Russian Marxists within the Russian Federation and later the USSR, like Sultan Galiev and Vasyl Shakhrai, considered the Soviet Regime a renewed version of Russian imperialism and colonialism.
Sentence 2: Vladimir Abramovich Rapoport (; 6 November 1907, Vitebsk – 17 June 1975, Moscow) was a Soviet cinematographer. Vladimir Rapoport received the Stalin Prize four times: in 1942, 1946, 1949, 1951 and the USSR State Prize in 1971.
  Fact 2.0: Vladimir Abramovich Rapoport was born on 6 November 1907 in Vitebsk.
  Fact 2.1: Vladimir Abramovich Rapoport died on 17 June 1975 in Moscow.
  Fact 2.2: Vladimir Abramovich Rapoport was a Soviet cinematographer.
  Fact 2.3: Vladimir Rapoport received the Stalin Prize four times.
  Fact 2.4: Vladimir Rapoport received the Stalin Prize in 1942, 1946, 1949 and 1951.
  Fact 2.5: Vladimir Rapoport received the USSR State Prize in 1971.

Retrieved items:
<item 1>
Imperialism
Trotsky, and others, believed that the revolution could only succeed in Russia as part of a world revolution. Lenin wrote extensively on the matter and famously
declared that Imperialism was the highest stage of capitalism. However, after Lenin's death, Joseph Stalin established 'socialism in one country' for the Soviet
Union, creating the model for subsequent inward looking Stalinist states and purging the early Internationalist elements. The internationalist tendencies of the
early revolution would be abandoned until they returned in the framework of a client state in competition with the Americans during the Cold War. With the
beginning of the new era, the after Stalin period called the "thaw", in the late 1950s, the new political leader Nikita Khrushchev put even more pressure on the
Soviet-American relations starting a new wave of anti-imperialist propaganda. In his speech on the UN conference in 1960, he announced the continuation of the
war on imperialism, stating that soon the people of different countries will come together and overthrow their imperialist leaders. Although the Soviet Union
declared itself anti-imperialist, critics argue that it exhibited tendencies common to historic empires.
</item 1>

<item 2>
Korean War
On 27 June 1950, two days after the KPA invaded and three months before the Chinese entered the war, President Truman dispatched the United States Seventh Fleet
to the Taiwan Strait, to prevent hostilities between the Nationalist Republic of China (Taiwan) and the People's Republic of China (PRC). On 4 August 1950, with
the PRC invasion of Taiwan aborted, Mao Zedong reported to the Politburo that he would intervene in Korea when the People's Liberation Army's (PLA) Taiwan
invasion force was reorganized into the PLA North East Frontier Force. China justified its entry into the war as a response to "American aggression in the guise
of the UN".
</item 2>

<item 3>
Korean War
On 25 June 1950, the United Nations Security Council unanimously condemned the North Korean invasion of the Republic of Korea, with UN Security Council
Resolution 82. The Soviet Union, a veto-wielding power, had boycotted the Council meetings since January 1950, protesting that the Republic of China (Taiwan),
not the People's Republic of China, held a permanent seat in the UN Security Council. After debating the matter, the Security Council, on 27 June 1950,
published Resolution 83 recommending member states provide military assistance to the Republic of Korea. On 27 June President Truman ordered U.S. air and sea
forces to help the South Korean regime. On 4 July the Soviet Deputy Foreign Minister accused the United States of starting armed intervention on behalf of South
Korea.
</item 3>

<item 4>
Communism in Korea
Alexandra Kim, a Korean who lived in Russia, is sometimes credited as the first Korean communist. She had joined the Bolsheviks in 1916. In 1917, Vladimir Lenin
sent her to Siberia to mobilize Koreans there against the counter-revolutionary forces and the Allied Expeditionary Forces. In Khabarovsk Kim was in charge of
external affairs at the Far - Eastern Department of the Party. There she met with Yi Dong - Wi, Kim Rip and other Korean independence fighters. Together they
founded the Korean People's Socialist Party, the first Korean communist party on June 28, 1918.
</item 4>

<item 5>
Korean War
A major consideration was the possible Soviet reaction in the event that the US intervened. The Truman administration was fretful that a war in Korea was a
diversionary assault that would escalate to a general war in Europe once the United States committed in Korea. At the same time, "[t]here was no suggestion from
anyone that the United Nations or the United States could back away from [the conflict]". Yugoslavia–a possible Soviet target because of the Tito-Stalin
Split—was vital to the defense of Italy and Greece, and the country was first on the list of the National Security Council's post-North Korea invasion list of
"chief danger spots". Truman believed if aggression went unchecked a chain reaction would be initiated that would marginalize the United Nations and encourage
Communist aggression elsewhere. The UN Security Council approved the use of force to help the South Koreans and the US immediately began using what air and
naval forces that were in the area to that end. The Administration still refrained from committing on the ground because some advisers believed the North
Koreans could be stopped by air and naval power alone.
</item 5>

<item 6>
Molotov–Ribbentrop Pact
When anti-German demonstrations erupted in Prague, Czechoslovakia, the Comintern ordered the Czech Communist Party to employ all of its strength to paralyze
"chauvinist elements." Moscow soon forced the Communist Parties of France and Great Britain to adopt an anti-war position. On 7 September, Stalin called Georgi
Dimitrov,[clarification needed] and the latter sketched a new Comintern line on the war. The new line—which stated that the war was unjust and imperialist—was
approved by the secretariat of the Communist International on 9 September. Thus, the various western Communist parties now had to oppose the war, and to vote
against war credits. Although the French Communists had unanimously voted in Parliament for war credits on 2 September and on 19 September declared their
"unshakeable will" to defend the country, on 27 September the Comintern formally instructed the party to condemn the war as imperialist. By 1 October the French
Communists advocated listening to German peace proposals, and Communist leader Maurice Thorez deserted from the French Army on 4 October and fled to Russia.
Other Communists also deserted from the army.
</item 6>

<item 7>
Korean War
Korea was ruled by Imperial Japan from 1910 until the closing days of World War II. In August 1945, the Soviet Union declared war on Imperial Japan, as a result
of an agreement with the United States, and liberated Korea north of the 38th parallel. U.S. forces subsequently moved into the south. By 1948, as a product of
the Cold War between the Soviet Union and the United States, Korea was split into two regions, with separate governments. Both claimed to be the legitimate
government of all of Korea, and neither accepted the border as permanent. The conflict escalated into open warfare when North Korean forces -- supported by the
Soviet Union and China -- moved into the south on 25 June 1950. On 27 June, the United Nations Security Council authorized the formation and dispatch of UN
forces to Korea to repel what was recognized as a North Korean invasion. Twenty - one countries of the United Nations eventually contributed to the UN force,
with the United States providing 88% of the UN's military personnel.
</item 7>

<item 8>
Korean War
The Chinese intervention in late October 1950 bolstered the Korean People's Air Force (KPAF) of North Korea with the MiG-15, one of the world's most advanced
jet fighters. The fast, heavily armed MiG outflew first-generation UN jets such as the F-80 (United States Air Force) and Gloster Meteors (Royal Australian Air
Force), posing a real threat to B-29 Superfortress bombers even under fighter escort. Fearful of confronting the United States directly, the Soviet Union denied
involvement of their personnel in anything other than an advisory role, but air combat quickly resulted in Soviet pilots dropping their code signals and
speaking over the wireless in Russian. This known direct Soviet participation was a casus belli that the UN Command deliberately overlooked, lest the war for
the Korean peninsula expand to include the Soviet Union, and potentially escalate into atomic warfare.
</item 8>

<item 9>
History of Korea
After the end of WWII in 1945, the Allies divided the country into a northern area, protected by the Soviets, and a southern area protected primarily by the
United States. In 1948, when the powers failed to agree on the formation of a single government, this partition became the modern states of North and South
Korea. The peninsula was divided at the 38th Parallel: the ``Republic of Korea ''was created in the south, with the backing of the US and Western Europe, and
the`` Democratic People's Republic of Korea'' in the north, with the backing of the Soviets and the communist People's Republic of China. The new premier of
North Korea, Kim il - Sung launched the Korean War in 1950 in an attempt to reunify the country under Communist rule. After immense material and human
destruction, the conflict ended with a cease - fire in 1953. The two nations officially remain at war because a peace treaty was never signed. Both states were
accepted into the United Nations in 1991.
</item 9>

<item 10>
Korean War
In April 1950, Stalin gave Kim permission to invade the South under the condition that Mao would agree to send reinforcements if they became needed. Stalin made
it clear that Soviet forces would not openly engage in combat, to avoid a direct war with the Americans. Kim met with Mao in May 1950. Mao was concerned that
the Americans would intervene but agreed to support the North Korean invasion. China desperately needed the economic and military aid promised by the Soviets.
At that time, the Chinese were in the process of demobilizing half of the PLA's 5.6 million soldiers. However, Mao sent more ethnic Korean PLA veterans to Korea
and promised to move an army closer to the Korean border. Once Mao's commitment was secured, preparations for war accelerated.
</item 10>
=== END ITEM id=95c53cf59db88fa4 ===
