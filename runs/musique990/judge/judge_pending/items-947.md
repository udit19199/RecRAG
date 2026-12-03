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

This file has 2 items.

=== ITEM id=241fcd2395806c93 ===
Gold sentences and facts:
Sentence 0: Crime School is a 1938 Warner Bros. film directed by Lewis Seiler and starring the Dead End Kids and Humphrey Bogart.
  Fact 0.0: Crime School is a 1938 Warner Bros. film.
  Fact 0.1: Crime School was directed by Lewis Seiler.
  Fact 0.2: Crime School stars the Dead End Kids.
  Fact 0.3: Crime School stars Humphrey Bogart.
Sentence 1: During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
  Fact 1.0: Humphrey Bogart had a film career of almost 30 years.
  Fact 1.1: Humphrey Bogart appeared in more than 75 feature films.
  Fact 1.2: In 1999, the American Film Institute ranked Humphrey Bogart as the greatest male star of Classic American cinema.
  Fact 1.3: Humphrey Bogart received three Academy Award nominations for Best Actor.
  Fact 1.4: Humphrey Bogart won one Academy Award for Best Actor.
  Fact 1.5: Humphrey Bogart's Academy Award for Best Actor was for The African Queen.

Retrieved items:
<item 1>
Humphrey Bogart
During a film career of almost 30 years, Bogart appeared in more than 75 feature films. In 1999, the American Film Institute ranked Bogart as the greatest male
star of Classic American cinema. Over his career, he received three Academy Award nominations for Best Actor, winning one (for The African Queen).
</item 1>

<item 2>
Elisabeth Shue
Elisabeth Judson Shue (born October 6, 1963) is an American actress, known for her roles in the films The Karate Kid (1984), Adventures in Babysitting (1987),
Cocktail (1988), Back to the Future Part II (1989), Back to the Future Part III (1990), Soapdish (1991), Leaving Las Vegas (1995), The Saint (1997), and Hollow
Man (2000). She has won several acting awards and has been nominated for an Academy Award, a Golden Globe and a BAFTA. She starred as Julie Finlay in the CBS
police drama CSI: Crime Scene Investigation from 2012 to 2015.
</item 2>

<item 3>
Casablanca (film)
Dooley Wilson as Sam. He was one of the few American - born members of the cast. A drummer, he had to fake playing the piano. Even after shooting had been
completed, producer Wallis considered dubbing over Wilson's voice for the songs. He had originally considered changing the character to a woman and casting
singers Hazel Scott, Lena Horne, or Ella Fitzgerald.
</item 3>

<item 4>
Big Stan
Big Stan is a 2007 American prison comedy directed and produced by Rob Schneider, who also starred in the film. The film co-stars Jennifer Morrison, Scott
Wilson and David Carradine. The film also features Henry Gibson in his final role. Although released in some markets during the fall of 2008, it was released
straight to DVD in the U.S. on March 24, 2009. It debuted at number 17 on the DVD rental charts of March 23–30, 2009. On the radio show "Loveline", Schneider
stated that this film will be an "anti-man-raping" film — referring to prison rape.
</item 4>

<item 5>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 5>

<item 6>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 6>

<item 7>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 7>

<item 8>
70th Academy Awards
The winners were announced during the awards ceremony on March 23, 1998. With eleven awards, Titanic tied with Ben - Hur for the most academy awards in Oscar
history. It also became the first film to win Best Picture without a screenplay nomination since 1965's The Sound of Music. Best Actress winner Helen Hunt was
the first performer to win an Oscar while concurrently starring in a television series; Jack Nicholson became the fourth performer to win at least three acting
Oscars. Both won for their roles in As Good as it Gets, making it the seventh film to win both lead acting awards. Nominated for their performances as Rose
DeWitt Bukater in Titanic, Best Actress nominee Kate Winslet and Best Supporting Actress nominee Gloria Stuart became the first pair of actress nominated for
portraying the same character in the same film. At age 87, Stuart also became the oldest performer nominated for a competitive Oscar.
</item 8>

<item 9>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 9>

<item 10>
Crime School
Crime School is a 1938 Warner Bros. film directed by Lewis Seiler and starring the Dead End Kids and Humphrey Bogart.
</item 10>
=== END ITEM id=241fcd2395806c93 ===

=== ITEM id=600df4a0ba8bff20 ===
Gold sentences and facts:
Sentence 0: WMOP is a commercial radio station in Ocala, Florida, broadcasting to the Gainesville-Ocala, Florida area on 900 AM. WMOP is the FOX Sports Radio affiliate for Ocala; additionally, it produces local content which is also broadcast on Gainesville station WGGG, owned by the same company and co-marketed together with WMOP as "Florida Sports Talk Radio". WMOP originally signed on in 1953. The current sports format began in 1996.
  Fact 0.0: WMOP is a commercial radio station in Ocala, Florida.
  Fact 0.1: WMOP broadcasts to the Gainesville-Ocala, Florida area on 900 AM.
  Fact 0.2: WMOP is the FOX Sports Radio affiliate for Ocala.
  Fact 0.3: WMOP produces local content that is also broadcast on Gainesville station WGGG.
  Fact 0.4: WGGG is owned by the same company as WMOP.
  Fact 0.5: WMOP and WGGG are co-marketed together as Florida Sports Talk Radio.
  Fact 0.6: WMOP originally signed on in 1953.
  Fact 0.7: The current sports format of WMOP began in 1996.
Sentence 1: Ocala (/ oʊ ˈkælə / oh - KAL - ə) is a city located in Northern Florida. As of the 2013 census, its population, estimated by the United States Census Bureau, was 57,468, making it the 45th most populated city in Florida.
  Fact 1.0: Ocala is a city located in Northern Florida.
  Fact 1.1: As of the 2013 census, the population of Ocala, estimated by the United States Census Bureau, was 57,468.
  Fact 1.2: Ocala is the 45th most populated city in Florida.

Retrieved items:
<item 1>
WOCA
WOCA is a commercial radio station in Ocala, Florida, broadcasting to the Ocala area on 1370 AM. WOCA broadcasts a variety of syndicated and
conservative-leaning programs, including "The Glenn Beck Program" and "The Clark Howard Show" each weekday, and Fox Sports Radio on weekends. The station also
produces shows for a number of local commentators. WOCA signed on on November 19, 1957 as WHYS. In 1959, the call letters were changed to WKOS. In 1965, the
station adopted a Top 40 format as WWKE. The station then switched to the current calls, WOCA in 1983.
</item 1>

<item 2>
WKWL
WKWL (1230 AM) is a radio station licensed to serve the community of Florala, Alabama. The station is owned by Florala Broadcasting Co., Inc. It airs a Classic
Pop format to the central Florida Panhandle and central southern Alabama.
</item 2>

<item 3>
Wright, Florida
Wright is a census-designated place (CDP) in Okaloosa County, Florida, United States. The population was 23,127 at the 2010 United States Census. It is part of
the Fort Walton Beach–Crestview–Destin Metropolitan Statistical Area.
</item 3>

<item 4>
WOLR
WOLR (91.3 FM) is a Christian contemporary music formatted radio station licensed to serve the community of Lake City, Florida, United States. The station's
broadcast license is held by Faith Radio Network, Inc.
</item 4>

<item 5>
WPFM
WPFM "K-Love" is a commercial radio station located in Panama City, Florida, licensed to broadcast on 107.9 FM. WPFM is owned and operated by Educational Media
Foundation and formerly aired a Rhythmic Top 40 music format branded as "Hot 107.9".
</item 5>

<item 6>
WMEZ
WMEZ is a soft rock radio station in the Pensacola, Florida, market owned by Cumulus Media Inc. through licensee Cumulus Licensing LLC. It broadcasts an adult
contemporary format using the name "Today's Soft Rock 94.1" on FM frequency 94.1 MHz. Its studios are in Pensacola and its transmitter is near Robertsdale,
Alabama.
</item 6>

<item 7>
WIOD
WIOD (610 AM) is a talk radio-formatted radio station in Miami, Florida, owned by iHeartMedia. Its studios are located at the iHeart Broadcasting Complex in
Miramar and the transmitter site is in North Bay Village next to studios and offices of FOX Television affiliate WSVN. Most of WIOD's weekday schedule is made
up of nationally syndicated talk programs, including Rush Limbaugh, Sean Hannity, Glenn Beck and George Noory. A weekday morning news-talk program is hosted by
Jimmy Cefalo.
</item 7>

<item 8>
WMOP
WMOP is a commercial radio station in Ocala, Florida, broadcasting to the Gainesville-Ocala, Florida area on 900 AM. WMOP is the FOX Sports Radio affiliate for
Ocala; additionally, it produces local content which is also broadcast on Gainesville station WGGG, owned by the same company and co-marketed together with WMOP
as "Florida Sports Talk Radio". WMOP originally signed on in 1953. The current sports format began in 1996.
</item 8>

<item 9>
WKTK
WKTK is a commercial radio station licensed in Crystal River, Florida, broadcasting to the Gainesville–Ocala, Florida area on 98.5 FM.
</item 9>

<item 10>
WGGG
WGGG is a commercial radio station in Gainesville, Florida, broadcasting to the Gainesville-Ocala, Florida area on 1230 AM. WGGG is the NBC Sports Radio
affiliate for Gainesville; additionally, it broadcasts local content provided by Ocala station WMOP, owned by the same company and co-marketed together with
WGGG as "Florida Sports Talk".
</item 10>
=== END ITEM id=600df4a0ba8bff20 ===
