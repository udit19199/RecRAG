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

=== ITEM id=6704740e2c1478ff ===
Gold sentences and facts:
Sentence 0: The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) , grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series : Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
  Fact 0.0: Divergent (2014) is the first installment of the Divergent series.
  Fact 0.1: Divergent grossed over $288 million worldwide.
  Fact 0.2: The Divergent Series: Insurgent (2015) is the second installment of the Divergent series.
  Fact 0.3: The Divergent Series: Insurgent grossed over $297 million worldwide.
  Fact 0.4: The Divergent Series: Insurgent was the first Divergent film released in IMAX 3D.
  Fact 0.5: The Divergent Series: Allegiant (2016) is the third installment of the Divergent series.
  Fact 0.6: The Divergent Series: Allegiant grossed $179 million.
  Fact 0.7: The first three films of the Divergent series have grossed over $765 million worldwide in total.
  Fact 0.8: The Divergent Series: Ascendant is a fourth film that was never made.
  Fact 0.9: The Divergent Series: Ascendant was never made due to The Divergent Series: Allegiant's poor showing at the box office.

Retrieved items:
<item 1>
The Divergent Series
I 'm thrilled ! '' The producers said about his casting : `` We took our time to find the right actor to fill the role of Four , and Theo is definitely the
perfect fit . Veronica has crafted a truly iconic character in Four and we can not wait to begin production and bring him and this story to life for millions of
fans around the world . '' Production ( edit ) Filming for the franchise began on April 16 , 2013 . Film Producers Director Screenwriters Novel by Veronica Roth
Divergent Fisher , Lucy Lucy Fisher Douglas Wick Pouya Shabazian Burger , Neil Neil Burger Evan Daugherty Vanessa Taylor Divergent The Divergent Series :
Insurgent Schwentke , Robert Robert Schwentke Akiva Goldsman Brian Duffield Insurgent The Divergent Series : Allegiant Noah Oppenheim Adam Cooper Bill Collage
Allegiant The Divergent Series : Ascendant Lee Toland Krieger Lucy Fisher , Douglas Wick , and Pouya Shabazian have been producers for all four films in the
series . Veronica Roth and Neil Burger have acted as executive producers on the first two films .
</item 1>

<item 2>
The Divergent Series
Veronica Roth and Neil Burger have acted as executive producers on the first two films . Summit Entertainment and Lionsgate collaborated on all four films . On
April 11 , 2014 , the studio decided to split the final book , Allegiant , into two parts , much like Harry Potter and the Deathly Hallows -- Parts 1 and 2 ,
The Twilight Saga : Breaking Dawn -- Parts 1 and 2 , and The Hunger Games : Mockingjay -- Parts 1 and 2 . Directors ( edit ) Neil Burger directed the first film
, Divergent , and was originally going to direct the sequel , The Divergent Series : Insurgent , but in December 2013 it was announced that Burger would not
return , due to him still working on post-production work for the first film . Speaking on the subject the director stated , `` There was no breathing room .
They were like , ' We 're holding to a March 2015 release date , and we have to start no later than May 2014 . ' It was a recipe for failure , at least with me
on board . I would n't be able to do either thing right .
</item 2>

<item 3>
The Divergent Series
Box office performance ( edit ) Film Release date Budget Box office gross Box office ranking Ref ( s ) North America Other territories Worldwide All time North
America All time worldwide Divergent March 21 , 2014 ( 2014 - 03 - 21 ) $85 million $150,947,895 $137,937,923 $288,885,818 # 283 # 375 The Divergent Series :
Insurgent March 20 , 2015 ( 2015 - 03 - 20 ) $110 million $130,179,072 $167,097,257 $297,276,329 # 392 # 372 The Divergent Series : Allegiant March 18 , 2016 (
2016 - 03 - 18 ) $110 million $66,184,051 $113,062,817 $179,246,868 # 1,088 # TBA Total $305 million $347,311,018 $418,097,997 $765,409,
</item 3>

<item 4>
The Divergent Series
The first installment , Divergent ( 2014 ) , grossed over $288 million worldwide , while the second installment , The Divergent Series : Insurgent ( 2015 ) ,
grossed over $297 million worldwide . Insurgent was also the first Divergent film to be released in IMAX 3D . The third installment , The Divergent Series :
Allegiant ( 2016 ) , grossed $179 million . Thus , the first three films of the series have grossed over $765 million worldwide . A fourth film , The Divergent
Series : Ascendant was never made , due to Allegiant 's poor showing at the box office .
</item 4>

<item 5>
The Divergent Series
In August 2017 , Starz and Lionsgate Television announced that they were beginning to develop the TV series . Recurring cast and characters ( edit ) See also :
List of Divergent characters Character Films Divergent ( 2014 ) The Divergent Series : Insurgent ( 2015 ) The Divergent Series : Allegiant ( 2016 ) The
Divergent Series : Ascendant ( TBA ) Beatrice `` Tris '' Prior Shailene Woodley TBA Tobias `` Four '' Eaton Theo James TBA Christina Zoë Kravitz TBA Peter Hayes
Miles Teller TBA Caleb Prior Ansel Elgort TBA Marcus Eaton Ray Stevenson Tori Wu Maggie Q Jeanine Matthews Kate Winslet Natalie Prior Ashley Judd Eric Coulter
Jai Courtney Max Mekhi Phifer Will Ben Lloyd - Hughes Andrew Prior Tony Goldwyn Lauren Justine Wachsberger Evelyn Johnson - Eaton Naomi Watts TBA Johanna Reyes
Octavia Spencer Uriah Pedrad Keiynan Lonsdale Edgar Jonny Weston David Jeff Daniels TBA Matthew Bill Skarsgård TBA Al Christian Madsen Molly Amy Newbold Edward
Ben Lamb Jack Kang Daniel Dae Kim Marlene Suki
</item 5>

<item 6>
The Divergent Series
The Hollywood Reporter . Retrieved June 8 , 2013 . ^ Jump up to : `` ' Divergent ' has found its ' Four ' ! Theo James talks about starring in the next big YA
franchise '' . Retrieved June 8 , 2013 . Jump up ^ `` Veronica Roth and Lionsgate Movie Studio Respond to Theo James Casting in The Divergent Movie '' .
Retrieved June 8 , 2013 . Jump up ^ `` ' Divergent ' Director Neil Burger Explains Why He Wo n't Return for the Sequel '' . Jump up ^ `` ' Insurgent ' Director
Robert Schwentke to Return for ' Allegiant : Part 1 ' '' . Retrieved December 5 , 2014 . Jump up ^ `` ' Divergent ' movie casts Tori , Caleb , and Christina
roles '' . Hypable . Jump up ^ White , James ( March 15 , 2013 ) . `` Aaron Eckhart May Be Divergent '' . Empire . Retrieved May 24 , 2013 .
</item 6>

<item 7>
The Divergent Series
I would n't be able to do either thing right . I reluctantly let it go '' . In February 2014 , it was confirmed that Robert Schwentke would direct the sequel
instead . On December 5 , 2014 , it was announced that Schwentke would return for The Divergent Series : Allegiant . Scripts ( edit ) Snow White and the
Huntsman screenwriter Evan Daugherty and Hope Springs screenwriter Vanessa Taylor co-wrote the screenplay for Divergent . During the time that Neil Burger was
originally going to direct the sequel , Brian Duffield was recruited to write the screenplay for The Divergent Series : Insurgent , but after Burger dropped out
of the film and Robert Schwentke took over as director , he brought in Akiva Goldsman and Mark Bomback to rewrite Duffield 's script . The screenplay for the
two - part finale , The Divergent Series : Allegiant and Ascendant , was written by Noah Oppenheim , Adam Cooper , Bill Collage , and Stephen Chbosky .
</item 7>

<item 8>
The Divergent Series
On December 16 , 2013 , it was announced that Neil Burger , director of Divergent , would not return to direct Insurgent as he was still working on the first
film . On February 13 , 2014 , it was announced that Robert Schwentke was offered the director position for the film and that Akiva Goldsman had been hired to
re-write Duffield 's script . Also in December 2013 , Summit Entertainment announced that the film adaptation of Allegiant , the third and final novel in the
Divergent trilogy , would be released in March 2016 , serving as the finale of the series , which at the time was planned as a trilogy , but on April 11 , 2014
, the studio decided to split the novel into a two - part film , much the like the Harry Potter , Twilight , and Hunger Games franchises did with the finales of
their series .
</item 8>

<item 9>
The Divergent Series
On June 9 , 2014 , Rosa Salazar joined the cast as Lynn . On June 10 , 2014 , Australian actor Keiynan Lonsdale joined the cast as Uriah . On June 11 , 2014 ,
Emjay Anthony joined the cast as Hector . On April 28 , 2015 , it was reported that Golden Globe nominee Jeff Daniels joined the cast for Allegiant as David ,
the leader of the Bureau of Genetic Welfare . On May 1 , 2015 , it was announced that Bill Skarsgård had joined the cast as Matthew . Filming ( edit ) Principal
photography of Divergent began on April 16 , 2013 , and concluded on July 16 , 2013 . Almost all of the filming took place in Chicago with reshoots taking place
from January 24 -- 26 , 2014 , in Los Angeles . Principal photography for The Divergent Series : Insurgent began on May 27 , 2014 , in Atlanta , Georgia and
concluded on September 6 , 2014 . Filming took place at United States Penitentiary , Atlanta .
</item 9>

<item 10>
The Divergent Series
For the mathematical use , see Divergent series . The Divergent Series Produced by Lucy Fisher Douglas Wick Pouya Shabazian Based on The Divergent trilogy by
Veronica Roth Starring Shailene Woodley Theo James Zoë Kravitz Miles Teller Ansel Elgort Production company Red Wagon Entertainment Summit Entertainment
Distributed by Summit Entertainment Lionsgate Release date 1 : March 21 , 2014 ( 2014 - 03 - 21 ) 2 : 000000002015 - 03 - 20 - 0000 March 20 , 2015 3 :
000000002016 - 03 - 18 - 0000 March 18 , 2016 4 : Cancelled Running time 379 minutes ( 3 films ) Country United States Language English Budget Total ( 3 films )
: $305 million Box office Total ( 3 films ) : $765,409,015 The Divergent Series is a feature film trilogy based on the Divergent novels by the American author
Veronica Roth . Distributed by Summit Entertainment and Lionsgate Films , the series consists of three science fiction films set in a dystopian society .
</item 10>

<item 11>
The Divergent Series
Variety . Jump up ^ `` ' Divergent ' Threequel ' Allegiant ' Taps ' Maze Runner ' Writer ( Exclusive ) '' . Jump up ^ `` ' Insurgent ' Director Robert Schwentke
Returning for ' Allegiant Part 1 ′ ( EXCLUSIVE ) '' . Variety . ^ Jump up to : Mia Galuppo ( September 10 , 2015 ) . `` Final Two ' Divergent ' Films Get New
Titles , Logos '' . The Hollywood Reporter . ( Prometheus Global Media ) . Retrieved September 11 , 2015 . Jump up ^ `` Shailene Woodley Talks ' Divergent '
Movie Casting '' . Retrieved June 8 , 2013 . Jump up ^ `` Who Has ' Divergent ' Chemistry With Shailene Woodley ? '' . Retrieved June 8 , 2013 . Jump up ^ Kit ,
Borys . `` Jack Reynor Lands Starring Role in ' Transformers 4 ' '' . The Hollywood Reporter . Retrieved June 8 , 2013 .
</item 11>

<item 12>
The Divergent Series
The Divergent Series : Allegiant ( 2016 ) ( edit ) Main article : The Divergent Series : Allegiant On December 16 , 2013 , Summit Entertainment announced that
the film adaptation of Allegiant would be released on March 18 , 2016 . On April 11 , 2014 , Lionsgate announced that the film adaptation would be split into
two films with the first part titled , The Divergent Series : Allegiant -- Part 1 . The film was then re-titled as The Divergent Series : Allegiant . Tris must
escape with Four and go beyond the wall enclosing Chicago . For the first time ever , they will leave the only city and family they have ever known in order to
find a peaceful solution for their embroiled city . Once outside , old discoveries are quickly rendered meaningless with the revelation of shocking new truths .
Tris must quickly decide who she can trust as a ruthless battle ignites beyond the walls of Chicago . In order to survive , Tris will be forced to make
impossible choices about courage , allegiance , sacrifice and love .
</item 12>

<item 13>
The Divergent Series
311,018 $418,097,997 $765,409,015 Critical and public response ( edit ) Film Rotten Tomatoes Metacritic CinemaScore Divergent 41 % ( 203 reviews ) 48 ( 38
reviews ) The Divergent Series : Insurgent 28 % ( 184 reviews ) 42 ( 40 reviews ) A - The Divergent Series : Allegiant 12 % ( 171 reviews ) 33 ( 33 reviews )
See also ( edit ) 2010s portal Film in the United States portal Science fiction portal References ( edit ) ^ Jump up to : `` Summit Entertainment 's Post - '
Twilight ' Plans Are ' Divergent ' '' . Retrieved June 6 , 2013 . Jump up ^ `` ' Divergent ' Debuts to $4.9 Million , Lionsgate Greenlights ' Insurgent ' '' .
Retrieved May 27 , 2014 . Jump up ^ `` Lionsgate Splitting Third ' Divergent ' Book ' Allegiant ' into Two Films , Allegiant ( 2016 ) and Ascendant ( 2017 ) ''
. Variety .
</item 13>

<item 14>
The Divergent Series
Retrieved July 20 , 2013 . Jump up ^ Christina Radish ( May 2013 ) . `` Author Veronica Roth Talks DIVERGENT , the Film 's Casting , How Neil Burger 's Vision
Compares to Her Own , the Final Book ALLEGIANT , and More '' . Archived from the original on 2013 - 06 - 19 . Retrieved June 6 , 2013 . Jump up ^ Vlessing ,
Etan ( March 13 , 2013 ) . `` Analysts Boost Lionsgate Price Target on ' Ender 's Game ' , ' Divergent ' Prospects '' . reelchicago.com . Retrieved June 8 ,
2013 . ^ Jump up to : Trumbore , Dave ( December 16 , 2013 ) . `` Summit Sets Release Dates for DIVERGENT Threequel ALLEGIANT , Plus GODS OF EGYPT and STEP UP
ALL IN '' . Collider.com . Retrieved December 17 , 2013 . Jump up ^ Trumbore , Dave ( May 7 , 2013 ) .
</item 14>

<item 15>
The Divergent Series
by Veronica Roth Composer Junkie XL Joseph Trapanese N / A Cinematographer Alwin H. Küchler Florian Ballhaus Editor ( s ) Richard Francis - Bruce Nancy
Richardson Nancy Richardson Stuart Levy Stuart Levy N / A Production companies Red Wagon Entertainment Summit Entertainment Red Wagon Entertainment Summit
Entertainment Mandeville Films Red Wagon Entertainment Mandeville Films N / A Distributor Lionsgate Summit Entertainment N / A Running time 139 minutes 119
minutes 121 minutes TBA Release date March 21 , 2014 March 20 , 2015 March 18 , 2016 TBA Reception ( edit ) Further information on the reception of each film :
Divergent ( film ) § Reception , The Divergent Series : Insurgent § Reception , and The Divergent Series : Allegiant § Reception Though the first two films were
commercially successful , the series as a whole has not been well received by critics . Each successive film release has been rated lower than the previous
release on review aggregator websites . Negative reviews of the third novel Allegiant and the studios ' decision to split it into two films have been blamed for
the third film 's lackluster performance at the box office .
</item 15>

<item 16>
The Divergent Series
Lionsgate Motion Picture Group co-chairmen Rob Friedman and Patrick Wachsberger said in a statement that , `` Veronica Roth brings her captivating story to a
masterful conclusion in ' Allegiant , ' a rich , action - packed book with material that is ideally suited to two strong and fulfilling movies . The
storytelling arc and world of the characters lend themselves perfectly to two films , a storytelling strategy that has worked very well for us on the two
Twilight Breaking Dawn films and about which we 're tremendously enthusiastic for the two upcoming Mockingjay films of The Hunger Games franchise '' . Noah
Oppenheim was announced as the screenwriter for the first part of the Allegiant adaptation on July 9 , 2014 . On December 5 , 2014 , it was announced that
Robert Schwentke will return to direct Part 1 . On September 10 , 2015 , it was announced that the two films would be re-titled , with Part 1 being renamed as
The Divergent Series : Allegiant and Part 2 as The Divergent Series : Ascendant .
</item 16>

<item 17>
The Divergent Series
Madsen Molly Amy Newbold Edward Ben Lamb Jack Kang Daniel Dae Kim Marlene Suki Waterhouse Lynn Rosa Salazar Hector Emjay Anthony Edith Prior Janet McTeer Crew (
edit ) Occupation Films Divergent ( 2014 ) The Divergent Series : Insurgent ( 2015 ) The Divergent Series : Allegiant ( 2016 ) The Divergent Series : Ascendant
( TBA ) Director Neil Burger Robert Schwentke Lee Toland Krieger Producer ( s ) Douglas Wick Lucy Fisher Pouya Shabazian N / A Writer ( s ) Evan Daugherty
Vanessa Taylor Brian Duffield Akiva Goldsman Mark Bomback Noah Oppenheim Adam Cooper Bill Collage Based on Divergent by Veronica Roth Insurgent by Veronica Roth
Allegiant by Veronica Roth Composer Junkie XL Joseph Trapanese N / A Cinematographer Alwin H.
</item 17>

<item 18>
The Divergent Series
They have been produced by Lucy Fisher , Pouya Shabazian , and Douglas Wick . The series star Shailene Woodley and Theo James as lead characters Beatrice Prior
( Tris ) and Tobias Eaton ( Four ) , respectively . The supporting cast includes Ansel Elgort , Zoë Kravitz , and Miles Teller . Kate Winslet played the main
antagonist in the first two films . The first film in the series was directed by Neil Burger , while the second and third films were directed by Robert
Schwentke . The Veronica Roth novels consist primarily of the trilogy ( ' Divergent ' , ' Insurgent ' , ' Allegiant ' ) . Development began in 2011 following
Summit 's acquisition of the film rights to the Divergent novel in partnership with production company Red Wagon Entertainment . The studios announced
production on the sequel following the first film 's strong performance in Thursday late - night screenings , where it grossed $4.9 million . They acquired film
rights to the Allegiant novel in December 2013 , deciding in April 2014 to split the third novel into a two - part film adaptation .
</item 18>

<item 19>
The Divergent Series
. Deadline.com . Retrieved March 19 , 2016 . External links ( edit ) Official website Divergent on IMDb Divergent at AllMovie Divergent at Box Office Mojo
Divergent at Metacritic Divergent at Rotten Tomatoes ( hide ) Divergent series by Veronica Roth Book series Divergent Insurgent Allegiant Film series Divergent
The Divergent Series : Insurgent The Divergent Series : Allegiant Music Divergent : Original Motion Picture Soundtrack The Divergent Series : Insurgent --
Original Motion Picture Soundtrack Spin - offs Four : A Divergent Collection `` Free Four '' The World of Divergent : The Path to Allegiant Other Characters
Factions Retrieved from `` https://en.wikipedia.org/w/index.
</item 19>

<item 20>
The Divergent Series
Cancelled film ( edit ) A Third sequel to the film was initially planned , with a March 2017 release , based on the latter half of the Allegiant book . The
timing was changed to a June 2017 release , with Lee Toland Krieger then attached as the movie 's director . Ascendant ( TV Series ) ( edit ) In July 2016 ,
after the poor performance of the third film at the box office , the producers considered creating the fourth as a television film , which would add new
characters to the story who could continue in a spinoff television series , moving beyond the books . In September 2016 , Shailene Woodley stated on Today that
the film versus television decision was not finalized , and that it was `` a limbo waiting game '' . In the same interview Woodley spoke despairingly of the
chances of her returning to the project in a television format , although noting she would be open to returning to it as a theatrical film . In February 2017 ,
with the producers having confirmed that it would be a television project , it was announced that Woodley had backed out of her starring role .
</item 20>
=== END ITEM id=6704740e2c1478ff ===

=== ITEM id=997b1fb38c79fff3 ===
Gold sentences and facts:
Sentence 0: Sports - related costs for the Summer Games since 1960 is on average USD 5.2 billion and for the Winter Games USD 3.1 billion dollars . Severe cost overruns made the 2014 Winter Olympics the most expensive Olympics in history ; with Russian politician Boris Nemtsov citing allegations of corruption among government officials , and Allison Stewart of the Saïd Business School at Oxford citing tight relationships between the government and construction firms . While originally budgeted at US $12 billion , the budget expanded to US $51 billion , surpassing the estimated $44 billion cost of the 2008 Summer Olympics in Beijing , making Sochi the most expensive Olympics in history .
  Fact 0.0: Sports-related costs for the Summer Games since 1960 are on average USD 5.2 billion.
  Fact 0.1: Sports-related costs for the Winter Games are on average USD 3.1 billion.
Sentence 1: Host City Year Final Operating Budget Total Costs Taxpayer Contribution Profit / Loss Year Debt Paid Off Notes Athens Summer Olympics 1896 3,740,000 ₯ Donations by George Averoff of 1,000,000 ₯ covered potential losses London Summer Olympics 1908 US $394,000 est . £ 6,377 Chamonix Winter Olympics 1924 3,500,000 ₣ 2,000,000 ₣ Paris Summer Olympics 1924 5,496,610 ₣ Amsterdam Summer Olympics 1928 $1,183,000 $18,000 St. Moritz Winter Olympics 1928 CHF 706,000 CHF104 , 800 Los Angeles Summer Olympics 1932 $1,000,000 Berlin Summer Olympics 1936 $30,000,000 London Summer Olympics 1948 £ 761,688 £ 29,000 Helsinki Summer Olympics 1952 1,580,000,000 mk 49,000,000 mk Melbourne Summer Olympics 1956 A £ 5,400,000 A £ 300,000 Tokyo Summer Olympics 1964 US $ 72,000,000 Mexico City Summer Olympics 1968 US $ 176,000,000 Munich Summer Olympics 1972 1,972,000,000 DM Montreal Summer Olympics 1976 CDN $ 207,000,000 CDN $ 1,410,000,000 CDN $ 990,000,000 2006 A special tobacco tax was introduced in May 1976 to fund the loss Lake Placid Winter Olympics 1980 US $ 49,000,000 US $ 169,000,000 Moscow Summer Olympics 1980 US $ 231,000,000 US $ 1,350,000,000 USD $1,190,000,000 deficit This was the year that The United States and 64 other Nations boycotted due to the Soviet invasion of Afghanistan . Sarajevo Winter Olympics 1984 US $ 55,400,000 US $ 110,900,000 US $10,000,000 The first Olympics since 1948 to make a profit Los Angeles Summer Olympics 1984 US $ 320,000,000 US $ 413,000,000 $75,000,000 US $250,000,000 1984 The first Summer Olympics since 1932 to make a profit Calgary Winter Olympics 1988 CDN $ 438,000,000 CDN $ 899,000,000 CDN $ 425,000,000 CDN $ 32,000,000 1988 Seoul Summer Olympics 1988 USD $4,000,000,000 US $300,000,000 1988 A record profit for a government - run Olympiad Barcelona Summer Olympics 1992 US $ 850,000,000 US $ 9,300,000,000 US $10,000,000 1992 Operating costs were put at 9.1 % of the total cost . The vast majority of spending was to improve infrastructure . Albertville Winter Olympics 1992 USD $1,200,000,000 on infrastructure USD $67,000,000 Lillehammer Winter Olympics US $ 1,100,000,000 US $ 250,000,000 Atlanta Summer Olympics US $ 1,800,000,000 US $ 609,000,000 US $ 19,000,000 Despite the profit , Atlanta 's heavy reliance on corporate sponsorship drew criticism of commercialization Nagano Winter Olympics 1998 ~ US $ 10,000,000,000 in new infrastructure Net loss Estimated 2015 The full cost of the Nagano Olympics is unknown , due to Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordering accounting documents burned Sydney Summer Olympics 2000 A $ 6,600,000,000 A $ 3,000,000,000 ( A $ 363 , 5000 , 000 borne by the public ) A $ 2,050,000,000 USD $2,100,000,000 loss 2000 Salt Lake City Winter Olympics 2002 US $ 2,000,000,000 US $ 1,200,000,000 US $ 600,000,000 US $ 101,000,000 2002 Additional security costs were incurred in the wake of the September 11 attacks Athens Summer Olympics US $ 15,000,000,000 US $ 9,000,000,000 US $ 6,200,000,000 US $ 14,500,000,000 The cost of the 2004 Athens Summer Games has been cited as a contributor to the Greek government - debt crisis . Many of the venues lie vacant and rotting ; the Independent newspaper reports as many as 21 out of 22 are unused . Turin Winter Olympics 2006 US $ 700,000,000 USD $3,200,000 The Italian government created a lottery game to cover its financial losses . Beijing Summer Olympics 2008 US $ 44,000,000,000 CNY 1,000,000,000 ( US $ 146,000,000 ) 2008 Vancouver Winter Olympics CDN $ 1,700,000,000 ( US $ 1,260,000,000 ) US $ 6,400,000,000 US $ 2,300,000,000 CDN $ 1,900,000 Included in the total US $ 6,400,000,000 cost are the $1,000,000,000 for security , $2,500,000,000 for transportation extensions and upgrades , and $900,000,000 for the new Vancouver Convention Centre ( An additional $554,000,000 was spent by the city including a portion on the Olympic Village ) . London Summer Olympics 2012 US $ 10,400,000,000 US $ 14,600,000,000 US $ 4,400,000,000 GBP £ nil 2012 Additional costs include $90 million for converting the Olympic Stadium ( London ) to a football venue Sochi Winter Olympics 2014 US $ 51,000,000,000 US $ 53,150,000 The most expensive Olympic Games in history , surpassing the previous record set by the 2008 Beijing Summer Olympic Games . Rio de Janeiro Summer Olympics 2016 US $ 13,100,000,000 US $ 11.6 billion Pyeongchang Winter Olympics 2018 US $ 12,900,000,000 Tokyo Summer Olympics 2020 Beijing Winter Olympics 2022 Paris Summer Olympics 2024 TBA 2026 Winter Olympics 2026 Los Angeles Summer Olympics 2028 TBA 2032
  Fact 1.0: The Athens Summer Olympics of 1896 had a final figure of 3,740,000 ₯.
  Fact 1.1: Donations by George Averoff of 1,000,000 ₯ covered potential losses at the Athens Summer Olympics of 1896.
  Fact 1.2: The London Summer Olympics of 1908 had an estimated figure of US $394,000.
  Fact 1.3: The London Summer Olympics of 1908 had a figure of £ 6,377.
  Fact 1.4: The Chamonix Winter Olympics of 1924 had a figure of 3,500,000 ₣.
  Fact 1.5: The Chamonix Winter Olympics of 1924 had a figure of 2,000,000 ₣.
  Fact 1.6: The Paris Summer Olympics of 1924 had a figure of 5,496,610 ₣.
  Fact 1.7: The Amsterdam Summer Olympics of 1928 had figures of $1,183,000 and $18,000.
  Fact 1.8: The St. Moritz Winter Olympics of 1928 had figures of CHF 706,000 and CHF 104,800.
  Fact 1.9: The Los Angeles Summer Olympics of 1932 had a figure of $1,000,000.
  Fact 1.10: The Berlin Summer Olympics of 1936 had a figure of $30,000,000.
  Fact 1.11: The London Summer Olympics of 1948 had figures of £ 761,688 and £ 29,000.
  Fact 1.12: The Helsinki Summer Olympics of 1952 had figures of 1,580,000,000 mk and 49,000,000 mk.
  Fact 1.13: The Melbourne Summer Olympics of 1956 had figures of A £ 5,400,000 and A £ 300,000.
  Fact 1.14: The Tokyo Summer Olympics of 1964 had a figure of US $ 72,000,000.
  Fact 1.15: The Mexico City Summer Olympics of 1968 had a figure of US $ 176,000,000.
  Fact 1.16: The Munich Summer Olympics of 1972 had a figure of 1,972,000,000 DM.
  Fact 1.17: The Montreal Summer Olympics of 1976 had figures of CDN $ 207,000,000, CDN $ 1,410,000,000 and CDN $ 990,000,000.
  Fact 1.18: The Montreal Summer Olympics had its debt paid off in 2006.
  Fact 1.19: A special tobacco tax was introduced in May 1976 to fund the Montreal Olympics loss.
  Fact 1.20: The Lake Placid Winter Olympics of 1980 had figures of US $ 49,000,000 and US $ 169,000,000.
  Fact 1.21: The Moscow Summer Olympics of 1980 had figures of US $ 231,000,000 and US $ 1,350,000,000.
  Fact 1.22: The Moscow Summer Olympics of 1980 had a USD $1,190,000,000 deficit.
  Fact 1.23: The year 1980 was the year the United States and 64 other nations boycotted the Moscow Olympics due to the Soviet invasion of Afghanistan.
  Fact 1.24: The Sarajevo Winter Olympics of 1984 had figures of US $ 55,400,000, US $ 110,900,000 and US $10,000,000.
  Fact 1.25: The Sarajevo Winter Olympics of 1984 was the first Olympics since 1948 to make a profit.
  Fact 1.26: The Los Angeles Summer Olympics of 1984 had figures of US $ 320,000,000, US $ 413,000,000, $75,000,000 and US $250,000,000.
  Fact 1.27: The Los Angeles Summer Olympics of 1984 was the first Summer Olympics since 1932 to make a profit.
  Fact 1.28: The Calgary Winter Olympics of 1988 had figures of CDN $ 438,000,000, CDN $ 899,000,000, CDN $ 425,000,000 and CDN $ 32,000,000.
  Fact 1.29: The Calgary Winter Olympics had its debt paid off in 1988.
  Fact 1.30: The Seoul Summer Olympics of 1988 had figures of USD $4,000,000,000 and US $300,000,000.
  Fact 1.31: The Seoul Summer Olympics of 1988 was a record profit for a government-run Olympiad.
  Fact 1.32: The Barcelona Summer Olympics of 1992 had figures of US $ 850,000,000, US $ 9,300,000,000 and US $10,000,000.
  Fact 1.33: The Barcelona Summer Olympics had its debt paid off in 1992.
  Fact 1.34: Operating costs at the Barcelona Summer Olympics were 9.1 % of the total cost.
  Fact 1.35: The vast majority of Barcelona Summer Olympics spending was to improve infrastructure.
  Fact 1.36: The Albertville Winter Olympics of 1992 had a figure of USD $1,200,000,000 on infrastructure.
  Fact 1.37: The Albertville Winter Olympics of 1992 had a figure of USD $67,000,000.
  Fact 1.38: The Lillehammer Winter Olympics had figures of US $ 1,100,000,000 and US $ 250,000,000.
  Fact 1.39: The Atlanta Summer Olympics had figures of US $ 1,800,000,000, US $ 609,000,000 and US $ 19,000,000.
  Fact 1.40: Despite the profit, Atlanta's heavy reliance on corporate sponsorship drew criticism of commercialization.
  Fact 1.41: The Nagano Winter Olympics of 1998 had about US $ 10,000,000,000 spent on new infrastructure.
  Fact 1.42: The Nagano Winter Olympics had a net loss, with its debt paid off estimated for 2015.
  Fact 1.43: The full cost of the Nagano Olympics is unknown.
  Fact 1.44: The full cost of the Nagano Olympics is unknown because Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordered accounting documents burned.
  Fact 1.45: The Sydney Summer Olympics of 2000 had figures of A $ 6,600,000,000, A $ 3,000,000,000, A $ 363,5000,000 borne by the public, and A $ 2,050,000,000.
  Fact 1.46: The Sydney Summer Olympics of 2000 had a USD $2,100,000,000 loss.
  Fact 1.47: The Sydney Summer Olympics had its debt paid off in 2000.
  Fact 1.48: The Salt Lake City Winter Olympics of 2002 had figures of US $ 2,000,000,000, US $ 1,200,000,000, US $ 600,000,000 and US $ 101,000,000.
  Fact 1.49: The Salt Lake City Winter Olympics had its debt paid off in 2002.
  Fact 1.50: Additional security costs were incurred for the Salt Lake City Winter Olympics in the wake of the September 11 attacks.
  Fact 1.51: The Athens Summer Olympics of 2004 had figures of US $ 15,000,000,000, US $ 9,000,000,000, US $ 6,200,000,000 and US $ 14,500,000,000.
  Fact 1.52: The cost of the 2004 Athens Summer Games has been cited as a contributor to the Greek government debt crisis.
  Fact 1.53: Many of the Athens 2004 venues lie vacant and rotting.
  Fact 1.54: The Independent newspaper reports as many as 21 out of 22 Athens 2004 venues are unused.
  Fact 1.55: The Turin Winter Olympics of 2006 had figures of US $ 700,000,000 and USD $3,200,000.
  Fact 1.56: The Italian government created a lottery game to cover its financial losses from the Turin Winter Olympics.
  Fact 1.57: The Beijing Summer Olympics of 2008 had figures of US $ 44,000,000,000 and CNY 1,000,000,000 (US $ 146,000,000).
  Fact 1.58: The Beijing Summer Olympics had its debt paid off in 2008.
  Fact 1.59: The Vancouver Winter Olympics had figures of CDN $ 1,700,000,000 (US $ 1,260,000,000), US $ 6,400,000,000 and US $ 2,300,000,000.
  Fact 1.60: The Vancouver Winter Olympics row includes the figure CDN $ 1,900,000.
  Fact 1.61: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $1,000,000,000 for security.
  Fact 1.62: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $2,500,000,000 for transportation extensions and upgrades.
  Fact 1.63: The total US $ 6,400,000,000 cost of the Vancouver Winter Olympics includes $900,000,000 for the new Vancouver Convention Centre.
  Fact 1.64: An additional $554,000,000 was spent by the city of Vancouver, including a portion on the Olympic Village.
  Fact 1.65: The London Summer Olympics of 2012 had figures of US $ 10,400,000,000, US $ 14,600,000,000 and US $ 4,400,000,000.
  Fact 1.66: The London Summer Olympics of 2012 had GBP £ nil listed.
  Fact 1.67: Additional costs of the London 2012 Olympics include $90 million for converting the Olympic Stadium (London) to a football venue.
  Fact 1.68: The Sochi Winter Olympics of 2014 had figures of US $ 51,000,000,000 and US $ 53,150,000.
  Fact 1.69: The Sochi Winter Olympics of 2014 were the most expensive Olympic Games in history.
  Fact 1.70: The Sochi Winter Olympics of 2014 surpassed the previous record set by the 2008 Beijing Summer Olympic Games.
  Fact 1.71: The Rio de Janeiro Summer Olympics of 2016 had figures of US $ 13,100,000,000 and US $ 11.6 billion.
  Fact 1.72: The Pyeongchang Winter Olympics of 2018 had a figure of US $ 12,900,000,000.
  Fact 1.73: The table lists the Tokyo Summer Olympics of 2020, the Beijing Winter Olympics of 2022, the Paris Summer Olympics of 2024 and the 2026 Winter Olympics.
  Fact 1.74: The table contains TBA entries alongside the 2020 to 2032 Games.
  Fact 1.75: The table lists the Los Angeles Summer Olympics of 2028 and the 2032 Olympics.

Retrieved items:
<item 1>
Cost of the Olympic Games
Retrieved 2014 - 02 - 07 . ^ Jump up to : `` Beijing Olympiad : Profit or Loss ? '' . China Internet Information Center . Retrieved 2008 - 08 - 17 . ^ Jump up
to : `` XV Olympic Winter Games : Official Report '' ( PDF ) . International Olympic Committee . 1988 . Retrieved 2014 - 02 - 13 . Jump up ^ Flyvbjerg , Bent ;
Allison Stewart ( 2012 ) . `` Olympic Proportions : Cost and Cost Overrun at the Olympics 1960 - 2012 '' . Working Paper . Saïd Business School , University of
Oxford . Jump up ^ Brunet , Ferran ( 1995 ) . An economic analysis of the Barcelona'92 Olympic Games : resources , financing and impacts `` . Working Paper .
Universitat Autònoma de Barcelona ^ Jump up to : `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 .
</item 1>

<item 2>
Cost of the Olympic Games
000,000 US $ 1,350,000,000 USD $1,190,000,000 deficit This was the year that The United States and 64 other Nations boycotted due to the Soviet invasion of
Afghanistan .
</item 2>

<item 3>
Cost of the Olympic Games
Retrieved 2014 - 02 - 12 . Jump up ^ `` Sydney 2000 - Auditor Slams Costs '' . Archived from the original on 2005 - 02 - 07 . Jump up ^ `` Hosting the Olympics
: cash cow or money pit ? '' . Retrieved 2012 - 12 - 17 . Jump up ^ Roberts , Selena ( 2002 - 02 - 04 ) . `` IOC 's Rogge Steps into the Cold - Feb 4 , 2002 -
The New York Times '' . Retrieved 2010 - 02 - 13 . Jump up ^ `` Olympics budget nearly $2,000,000,000 - Dec 11 , 2001 - Sports Illustrated '' . CNN . 2001 - 12
- 11 . Retrieved 2014 - 02 - 12 . Jump up ^ `` Mitt Romney 's Olympic history in the spotlight '' . The Daily Telegraph ( Sydney ) . 28 July 2012 . Jump up ^ ``
Salt Lake Tops Forecast - 2002 - 09 - 18 - The New York Times '' .
</item 3>

<item 4>
Cost of the Olympic Games
July 9 , 2010 . Retrieved February 4 , 2013 . ^ Jump up to : `` Vancouver 's Olympic Games overstated legacy and ignored true costs - 2014 - 02 - 07 - Rabble
Canada '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` IOC HEAD ROGGE HAPPY THAT 2010 VANCOUVER GAMES ARE ON TRACK - 2014 - 02 - 12 - TSN.ca '' . Retrieved 2014 -
02 - 12 . Jump up ^ `` VANCOUVER 2010 TAKES ITS FINAL BOW WITH POSITIVE FINANCIAL FIGURES '' . Retrieved 20 June 2017 . Jump up ^ `` Winner 's curse ? The
economics of hosting the Olympic Games '' . CBC News . July 30 , 2012 . Retrieved February 14 , 2013 . Jump up ^ `` Olympics cost B.C. $925 M '' . CBC News .
July 9 , 2010 . Retrieved February 14 , 2013 .
</item 4>

<item 5>
Cost of the Olympic Games
17 , 2014 , Jump up ^ http://qz.com/753250/rio-2016-is-hosting-the-olympics-ever-worth-it/ Jump up ^
http://olympics.nbcsports.com/2017/06/14/rio-olympics-cost-13-billion/ Jump up ^ `` Finance '' . 2016 Working Group Report ( PDF ) . International Olympic
Committee . March 14 , 2008 . p. 88 . Retrieved March 2 , 2010 . Jump up ^ `` Finance '' ( PDF ) . Rio de Janeiro 2016 Candidate File ( PDF ) . 1 . Brazilian
Olympic Committee . February 16 , 2009 . Archived from the original ( PDF ) on March 20 , 2009 . Retrieved March 2 , 2010 . Jump up ^ Settimi , Christina . ``
By The Numbers : The 2018 Pyeongchang Winter Olympics '' . Forbes . Retrieved 2018 - 03 - 04 .
</item 5>

<item 6>
Cost of the Olympic Games
000,000,000 US $ 1,200,000,000 US $ 600,000,000 US $ 101,000,000 2002 Additional security costs were incurred in the wake of the September 11 attacks Athens
Summer Olympics US $ 15,000,000,000 US $ 9,000,000,000 US $ 6,200,000,000 US $ 14,500,000,000 The cost of the 2004 Athens Summer Games has been cited as a
contributor to the Greek government - debt crisis . Many of the venues lie vacant and rotting ; the Independent newspaper reports as many as 21 out of 22 are
unused . Turin Winter Olympics 2006 US $ 700,000,000 USD $3,200,000 The Italian government created a lottery game to cover its financial losses .
</item 6>

<item 7>
Cost of the Olympic Games
The table below is listing the not so hard costs of the Games . Due to the multitude of reporting methods , the table contains both the operating costs and
total final costs ( which include various infrastructure upgrades and security costs ) , known and not estimated . Net loss or gain are measured against the
operating budgets . Intangible costs ( such as to the environment and society ) and not so total benefits ( through tourism ) are not included here . Contents (
hide ) 1 Table 2 See also 3 References 4 External links Table ( edit ) Host City Year Final Operating Budget Total Costs Taxpayer Contribution Profit / Loss
Year Debt Paid Off Notes Athens Summer Olympics 1896 3,740,000 ₯ Donations by George Averoff of 1,000,000 ₯ covered potential losses London Summer Olympics 1908
US $394,000 est . £ 6,377 Chamonix Winter Olympics 1924 3,500,000 ₣ 2,000,000 ₣ Paris Summer Olympics 1924 5,496,610 ₣ Amsterdam Summer Olympics 1928 $1,183,000
$18,000 St.
</item 7>

<item 8>
Cost of the Olympic Games
London Summer Olympics 2012 US $ 10,400,000,000 US $ 14,600,000,000 US $ 4,400,000,000 GBP £ nil 2012 Additional costs include $90 million for converting the
Olympic Stadium ( London ) to a football venue Sochi Winter Olympics 2014 US $ 51,000,000,000 US $ 53,150,000 The most expensive Olympic Games in history ,
surpassing the previous record set by the 2008 Beijing Summer Olympic Games . Rio de Janeiro Summer Olympics 2016 US $ 13,100,000,000 US $ 11.6 billion
Pyeongchang Winter Olympics 2018 US $ 12,900,000,000 Tokyo Summer Olympics 2020 Beijing Winter Olympics 2022 Paris Summer Olympics 2024 TBA 2026 Winter Olympics
2026 Los Angeles Summer Olympics 2028 TBA 2032 See also ( edit ) List of megaprojects References ( edit ) Jump up ^ Bennetts , Marc ( 19 January 2014 ) .
</item 8>

<item 9>
Cost of the Olympic Games
Jump up ^ `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 . Jump up ^ `` Turin Winter Olympics 2006 - 2014 - 02 -
06 - CIPRA : Living in the Alps '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 -
02 - 07 . Jump up ^ `` Beijing Olympics to cost China 44,000,000,000 dollars - 2008 - 06 - 08 - Pravda News '' . Retrieved 2014 - 02 - 12 . Jump up ^ `` Beijing
Olympics ' profit exceeds 1b yuan '' . Jump up ^ `` Olympics cost B.C. $925 M '' . CBC Sports . July 9 , 2010 . Retrieved February 4 , 2013 .
</item 9>

<item 10>
Cost of the Olympic Games
July 9 , 2010 . Retrieved February 14 , 2013 . Jump up ^ `` London 2012 - Final cost of London 2012 Games revealed '' . Yahoo . October 23 , 2012 . Retrieved
April 3 , 2013 . Jump up ^ Gibson , Owen ( October 24 , 2012 ) . `` Olympic Games 2012 olympics olys , Paralympics 2012 , Olympic legacy , Olympic Stadium ,
London ( News ) , UK news , Politics , Sport '' . The Guardian . London . Jump up ^ `` London Olympics exceed initial budget by £ 6.52 bn '' . Newstatesman.com
. Retrieved 2014 - 02 - 07 . Jump up ^ `` Locog London Organising Committee of the Olympic and Paralympic Games , Olympic Games 2012 olympics olys , British
Olympic Association , Sport politics , Sport '' ( PDF ) . LOCOG FINAL ANNUAL REPORT Page 33 . London . March 31 , 2012 .
</item 10>

<item 11>
Cost of the Olympic Games
`` Winter Olympics 2014 : Sochi Games `` nothing but a monstrous scam , '' says Kremlin critic Boris Nemtsov `` . Telegraph . London . Retrieved 4 February 2014
. Jump up ^ `` The Sochi Olympics : Castles in the sand '' . The Economist. 13 July 2013 . Retrieved 8 August 2013 . ^ Jump up to :
http://library.la84.org/SportsLibrary/JOH/JOHv1n1/JOHv1n1f.pdf ^ Jump up to :
https://www.telegraph.co.uk/sport/olympics/2307426/London-2012-must-learn-from-the-1bn-Sydney-hangover.html ^ Jump up to : `` Official Report of the XXIst
Olympiad Montréal 1976 '' ( PDF ) . International Olympic Committee . 1978 . Retrieved 2014 - 02 - 13 . ^ Jump up to : `` XIII Olympic Winter Games Lake Placid
- Final Report '' ( PDF ) . International Olympic Committee . Retrieved 2014 - 02 - 13 .
</item 11>

<item 12>
Cost of the Olympic Games
London . March 31 , 2012 . The results for the period show a net profit ( ... ) which matches brought forward losses therefore bringing the cumulative financial
position of the Company to £ nil . Jump up ^ Bond , David ( 2012 - 03 - 22 ) . `` BBC Sport - West Ham get Olympic Stadium after government ups funding '' .
Bbc.co.uk . Retrieved 2014 - 02 - 07 . Jump up ^ `` Sochi 2014 : the costliest Olympics yet but where has all the money gone ? '' . The Guardian . Retrieved
2014 - 02 - 12 . Jump up ^ Downie , Andrew . `` Sochi Winter Games made $53 million profit '' , Reuters , Rio De Janeiro , 27 February 2015 . Retrieved on 28
August 2017 . Jump up ^ Why Sochi Is By Far The Most Expensive Olympics Ever ADAM TAYLOR , JAN.
</item 12>

<item 13>
Cost of the Olympic Games
2002 - 09 - 18 . Retrieved 2010 - 02 - 13 . Jump up ^ `` As Olympic glow fades , Athens Questions $15,000,000,000 Cost - 2008 - 07 - 21 - The Christian Science
Monitor '' . Retrieved 2010 - 02 - 13 . Jump up ^ `` How the 2004 Olympics Triggered Greece 's Decline - 2012 - 08 - 02 - Bloomberg Business '' . Retrieved 2014
- 02 - 12 . Jump up ^ `` Olympics ' may cost Greece dear ' - 2004 - 06 - 02 - BBC NEWS '' . BBC News . 2004 - 06 - 02 . Retrieved 2014 - 02 - 12 . Jump up ^
Schlotterbeck , Bianca ( 19 January 2012 ) . `` Athens , Greece ( Summer , 2004 ) '' . Olympic Cities : Booms and Busts . CNBC . Retrieved 13 February 2013 .
Jump up ^ `` Olympic Cities : Booms and Busts '' .
</item 13>

<item 14>
Cost of the Olympic Games
Moritz Winter Olympics 1928 CHF 706,000 CHF104 , 800 Los Angeles Summer Olympics 1932 $1,000,000 Berlin Summer Olympics 1936 $30,000,000 London Summer Olympics
1948 £ 761,688 £ 29,000 Helsinki Summer Olympics 1952 1,580,000,000 mk 49,000,000 mk Melbourne Summer Olympics 1956 A £ 5,400,000 A £ 300,000 Tokyo Summer
Olympics 1964 US $ 72,000,000 Mexico City Summer Olympics 1968 US $ 176,000,000 Munich Summer Olympics 1972 1,972,000,000 DM Montreal Summer Olympics 1976 CDN $
207,000,000 CDN $ 1,410,000,000 CDN $ 990,000,000 2006 A special tobacco tax was introduced in May 1976 to fund the loss Lake Placid Winter Olympics 1980 US $
49,000,000 US $ 169,000,000 Moscow Summer Olympics 1980 US $ 231,000,000 US $ 1,350,000,000 USD $1,
</item 14>

<item 15>
Cost of the Olympic Games
Cost of the Olympic Games - wikipedia Cost of the Olympic Games Jump to : navigation , search This article possibly contains original research . Please improve
it by verifying the claims made and adding inline citations . Statements consisting only of original research should be removed . ( February 2018 ) ( Learn how
and when to remove this template message ) Sports - related costs for the Summer Games since 1960 is on average USD 5.2 billion and for the Winter Games USD 3.1
billion dollars . Severe cost overruns made the 2014 Winter Olympics the most expensive Olympics in history ; with Russian politician Boris Nemtsov citing
allegations of corruption among government officials , and Allison Stewart of the Saïd Business School at Oxford citing tight relationships between the
government and construction firms . While originally budgeted at US $12 billion , the budget expanded to US $51 billion , surpassing the estimated $44 billion
cost of the 2008 Summer Olympics in Beijing , making Sochi the most expensive Olympics in history . The table below is listing the not so hard costs of the
Games .
</item 15>

<item 16>
Cost of the Olympic Games
Retrieved 2014 - 02 - 07 . ^ Jump up to : Nina Berglund . `` Lillehammer marks OL anniversary '' . News In English . Retrieved February 7 , 2014 . compared to
the NOK 8,500,000,000 spent on Lillehammer ^ Jump up to : `` Exchange rate , US dollar ( USD ) '' . Norges Bank . Retrieved February 7 , 2014 . January 1994
7.5109 ^ Jump up to : Schlotterbeck , Bianca ( 19 January 2012 ) . `` Nagano , Japan ( Winter 1998 ) '' . Olympic Cities : Booms and Busts . CNBC . Retrieved 13
February 2013 . Jump up ^ Craig , David ( 2009 ) . Squandered . Constable & Robinson Limited . p. 300 . ISBN 9781849011617 . Jump up ^ `` Olympic glory at any
price ? - John Madden & James Giesecke - 26 Jul 2012 , Business Spectator '' .
</item 16>

<item 17>
Cost of the Olympic Games
Sarajevo Winter Olympics 1984 US $ 55,400,000 US $ 110,900,000 US $10,000,000 The first Olympics since 1948 to make a profit Los Angeles Summer Olympics 1984 US
$ 320,000,000 US $ 413,000,000 $75,000,000 US $250,000,000 1984 The first Summer Olympics since 1932 to make a profit Calgary Winter Olympics 1988 CDN $
438,000,000 CDN $ 899,000,000 CDN $ 425,000,000 CDN $ 32,000,000 1988 Seoul Summer Olympics 1988 USD $4,000,000,000 US $300,000,000 1988 A record profit for a
government - run Olympiad Barcelona Summer Olympics 1992 US $ 850,000,000 US $ 9,300,000,000 US $10,000,000 1992 Operating costs were put at 9.1 % of the total
cost . The vast majority of spending was to improve infrastructure . Albertville Winter Olympics 1992 USD $1,200,000,
</item 17>

<item 18>
Cost of the Olympic Games
Beijing Summer Olympics 2008 US $ 44,000,000,000 CNY 1,000,000,000 ( US $ 146,000,000 ) 2008 Vancouver Winter Olympics CDN $ 1,700,000,000 ( US $ 1,260,000,000
) US $ 6,400,000,000 US $ 2,300,000,000 CDN $ 1,900,000 Included in the total US $ 6,400,000,000 cost are the $1,000,000,000 for security , $2,500,000,000 for
transportation extensions and upgrades , and $900,000,000 for the new Vancouver Convention Centre ( An additional $554,000,000 was spent by the city including a
portion on the Olympic Village ) .
</item 18>

<item 19>
Cost of the Olympic Games
Albertville Winter Olympics 1992 USD $1,200,000,000 on infrastructure USD $67,000,000 Lillehammer Winter Olympics US $ 1,100,000,000 US $ 250,000,000 Atlanta
Summer Olympics US $ 1,800,000,000 US $ 609,000,000 US $ 19,000,000 Despite the profit , Atlanta 's heavy reliance on corporate sponsorship drew criticism of
commercialization Nagano Winter Olympics 1998 ~ US $ 10,000,000,000 in new infrastructure Net loss Estimated 2015 The full cost of the Nagano Olympics is
unknown , due to Nagano Olympic Bid Committee vice-secretary general Sumikazu Yamaguchi ordering accounting documents burned Sydney Summer Olympics 2000 A $
6,600,000,000 A $ 3,000,000,000 ( A $ 363 , 5000 , 000 borne by the public ) A $ 2,050,000,000 USD $2,100,000,000 loss 2000 Salt Lake City Winter Olympics 2002
US $ 2,000,000,000 US $ 1,200,000,
</item 19>

<item 20>
Cost of the Olympic Games
International Olympic Committee . Retrieved 2014 - 02 - 13 . ^ Jump up to : `` Official Report of the XXII Olympiad Moscow 1980 '' ( PDF ) . International
Olympic Committee . 1981 . Retrieved 2014 - 02 - 13 . ^ Jump up to : `` FINAL REPORT published by the Organising Committee of the XlVth Winter Olympic Games
1984 at Sarajevo '' ( PDF ) . ^ Jump up to : `` Official Report of the Games of the XXIIIrd Olympiad Los Angeles , 1984 '' ( PDF ) . International Olympic
Committee . 1985 . Retrieved 2014 - 02 - 13 . ^ Jump up to : Julia Campbell . `` Cost to Host Olympic Games Skyrockets '' . ABC News . Retrieved August 6 , 2013
. ^ Jump up to : `` Olympic Cities : Booms and Busts '' . Cnbc.com. 2012 - 01 - 19 . Retrieved 2014 - 02 - 07 .
</item 20>
=== END ITEM id=997b1fb38c79fff3 ===

=== ITEM id=585b699d8a0a60cb ===
Gold sentences and facts:
Sentence 0: The Pan-American Highway is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) , called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World Records , the Pan-American Highway is the world 's longest `` motorable road '' . However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all - terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea .
  Fact 0.0: The Pan-American Highway is a network of roads.
  Fact 0.1: The Pan-American Highway measures about 30,000 kilometres (19,000 mi) in total length.
  Fact 0.2: The Pan-American Highway has a rainforest break of approximately 160 km (100 mi).
  Fact 0.3: The rainforest break of the Pan-American Highway is called the Darién Gap.
  Fact 0.4: Apart from the Darién Gap, the Pan-American Highway links almost all of the Pacific coastal countries of the Americas.
  Fact 0.5: The Pan-American Highway links those countries in a connected highway system.
  Fact 0.6: According to Guinness World Records, the Pan-American Highway is the world's longest 'motorable road'.
  Fact 0.7: Because of the Darién Gap, it is not possible to cross between South America and Central America with conventional highway vehicles.
  Fact 0.8: Without an all-terrain vehicle, it is necessary to go around the terrestrial stretch of the Darién Gap by sea.

Retrieved items:
<item 1>
Pan-American Highway
However , because of the Darién Gap , it is not possible to cross between South America and Central America with conventional highway vehicles . Without an all
- terrain vehicle , it is necessary to circumnavigate this terrestrial stretch by sea . The Pan-American Highway passes through many diverse climates and
ecological types , from dense jungles , to arid deserts , some of which are passable only during the dry season , and in many regions driving is occasionally
hazardous .
</item 1>

<item 2>
Pan-American Highway
Pan-American Highway at David , Chiriquí The Pan-American ( or Inter-American ) highway passes through the Central American countries with the highway
designation of CA - 1 ( Central American Highway 1 ) . In Guatemala , it passes through 10 departments , including The Department Of Guatemala , where it passes
through Guatemala City . In El Salvador , it passes through the cities of Santa Ana , Santa Tecla , Antiguo Cuscatlán , San Salvador , San Martín , San Miguel ,
and crosses the border into Honduras at Amatillo . From Honduras , it passes into Nicaragua , passing though the Nicaraguan cities of Chinandega , Estelí ,
Sebaco Matagalpa , León , and Managua , before entering Costa Rica at Peñas Blancas . In Costa Rica , it passes through Liberia , San José , Cartago , Pérez
Zeledón , Palmares , Neily , before crossing into Panama at Paso Canoas . In Panama , it crosses the Panama Canal via the Centennial Bridge , and ends at Yaviza
, at the edge of the Darién Gap .
</item 2>

<item 3>
Pan-American Highway
The Pan American Highway Association claims U.S. Route 81 from its main point of separation from I - 35 south of McPherson , Kansas , to Watertown , South
Dakota , where it merges with I - 29 running north to the Canada -- US border near Winnipeg . There it links with the Thunder Bay - Alberta section of the Trans
- Canada . Unlike the interstate highways through San Antonio and Albuquerque , the claim for Highway 81 remains unofficial . Beyond Alberta , the Alaska
Highway through Alaska , Yukon and British Columbia is also claimed as a de facto part of the Pan-American Highway , as well as the Dalton Highway in Alaska .
The recently completed Dempster Highway that links Tuktoyaktuk and Inuvik with the Yukon Territory and the rest of Canada also reaches the Arctic Ocean but is
not claimed as part of the Pan-American system . Several intra-North American routes have names that make no direct reference to the Pan-American Highway , in
part because some sections follow highways that are not up to full freeway standard : The CanAm Highway follows Interstate 25 from El Paso to U.S.
</item 3>

<item 4>
Pan-American Highway
Panamericana -- Pan American Highway -- in Pichincha , Ecuador , near Cashapamba Panamericana -- northern Peru near Pacasmayo Panamericana near Puerto De Lomas
, Peru Panamericana in the Atacama Desert northern Chile GMC Suburban traveled all of the Pan-American Highway . Patagonia , Chile . Panamericana - Pan American
Highway - in the Cordillera de los Andes , southern Ecuador , near to Catacocha , 2500m / 8000 ft Elev . National Route 7 -- Pan-American Highway in Junín ,
Buenos Aires , Argentina See also ( edit ) CANAMEX Corridor Continental 1 Trans - Siberian Highway Buenos Aires References ( edit ) Jump up ^ French : Route /
Autoroute Panaméricaine / Transaméricaine , Portuguese : Rodovia / Auto - estrada Pan-americana , Spanish : Autopista / Carretera / Ruta Panamericana Jump up ^
`` A Gap in the Andes : Image of the Day '' . earthobservatory.nasa.gov. 2015 - 04 - 02 .
</item 4>

<item 5>
Pan-American Highway
Contents ( hide ) 1 Development and construction 2 Countries served 3 Hemispheric overview 4 Northern section 4.1 Alaska , Canada and the contiguous 48 states
of the United States 4.2 Mexico 4.3 Central America 5 Darién Gap 6 Southern section 6.1 Colombia and Venezuela 6.2 Ecuador , Peru , Chile , Argentina and
Paraguay 6.3 Brazil and Uruguay 6.4 Guyana , Suriname and French Guyana 7 West Indies section 8 Art and culture 9 Photo gallery 10 See also 11 References 12
Sources 13 External links Development and construction ( edit ) The concept of an overland route from one tip of the Americas to the other was originally
proposed at the First Pan-American Conference in 1889 as a railroad ; however , this proposal was never realized . The idea of building a highway emerged at the
Fifth International Conference of American States in 1923 . The first conference regarding construction of the highway occurred on October 5 , 1925 .
</item 5>

<item 6>
Pan-American Highway
The section of Interstate 35 in San Antonio , Texas is referred to as the Pan Am Expressway by locals . I - 35 is a northerly continuation of Mexico Highway 85
, the original official Mexican route , ending in Duluth , Minnesota , where Minnesota State Highway 61 continues to the Canada -- US border near Thunder Bay ,
Ontario . As a result , the Trans - Canada Highway from Alberta to Thunder Bay has been considered as a possible route for the Pan-American Highway . Interstate
25 in Albuquerque , New Mexico , was named the Pan-American Freeway , as an extension of highway 45 , the Mexican spur linking El Paso to the original route
along highway 85 north of Mexico City . This portion of I - 25 largely follows the historic Camino Real , and thus serves a culturally significant portion of
the Pan American system . Like I - 35 , the complete route of Interstate 25 is an official northerly continuation towards Alberta , where Highway 2 provides a
direct ( but unofficial ) link to the Alaska Highway . The Pan American Highway Association claims U.S.
</item 6>

<item 7>
Pan-American Highway
Travelers would then be able to ferry from Key West to Havana , drive to the eastern tip of Cuba , ferry to Haiti , drive through Haiti and the Dominican
Republic , and ferry again to Puerto Rico . Included in this system would also be a ferry from the western tip of Cuba to the Yucatán Peninsula . Mexico has
already surveyed a route which will run across the Yucatán , Campeche , and Chiapas to San Cristobal de Las Casas , on the Pan American Highway . ( `` The Pan
American Highway System '' by Travel Division Pan American Union , Washington D.C. October 1947 ) Art and culture ( edit ) Travel writer Tim Cahill wrote a book
, Road Fever , about his record - setting 24 - day drive from Ushuaia in the Argentine province of Tierra del Fuego to Prudhoe Bay in the U.S. state of Alaska
with professional long - distance driver Garry Sowerby , much of their route following the Pan-American Highway . In the British motoring show Top Gear , the
presenters drove on a section of the road in their off - road vehicles in the Bolivian Special .
</item 7>

<item 8>
Pan-American Highway
An additional route only partially complete is Interstate 69 which will eventually run northeasterly from the same Laredo border crossing to the Windsor -
Quebec City Corridor in Canada , the only NAFTA country where no official routes for the Pan-American Highway System have yet been defined . Northern section (
edit ) Alaska , Canada and the contiguous 48 States of the United States ( edit ) Interstate 35 in the U.S. state of Iowa . I - 35 is a de facto branch of the
Pan-American Highway In Canada , no particular road has been officially or unofficially designated as the Pan-American Highway ( the National Highway System ,
which includes but is not limited to the Trans - Canada Highway , is the country 's only official interprovincial highway system ) . However , some unofficial
claims have been made based on routes that are a natural extension of several key American highways that reach the Canada -- US border . British Columbia
Highway 97 and Highway 2 to Alberta both pick up where the southern end of the Alaska highway leaves off . Highway 97 becomes U.S. Route 97 at the Canada -- US
border and eventually ends at Interstate 5 in northern California .
</item 8>

<item 9>
Pan-American Highway
British Columbia Highway 99 provides an alternate route from Highway 97 just north of Cache Creek that runs through Whistler and Vancouver before ending at the
Canada -- US border at the north end of Interstate 5 in Washington State , the beginning of the official Pan-American route south of British Columbia .
Meanwhile , Alberta Highway 2 runs south and east to Alberta Highway 3 leading into Lethbridge , then south on Alberta Highway 4 to the Canada -- US border
where it becomes Interstate 15 in Montana , the first official stretch of the Pan-American Highway south of the Alberta route . I - 15 runs south all the way to
San Diego where it converges with Interstate 5 then heads east as Interstate 8 . This links indirectly via a short stretch of Interstate 10 to Interstate 19
that becomes a spur of the Pan-American highway through Mexico at the Nogales border crossing . In 1966 , the Federal Highway Administration designated the
entire Interstate Highway System part of the Pan-American Highway System . However comprehensive this designation , there are certain interstates and other
smaller highways that attract particular attention because of special names that have been officially or unofficially attached or identity claims that have been
made .
</item 9>

<item 10>
Pan-American Highway
The Independent ( UK ) . Retrieved 3 August 2010 . Sources ( edit ) Plan Federal Highway System , New York Times May 15 , 1932 page XX7 Reported from the Motor
World , New York Times January 26 , 1936 page XX6 Hemisphere Road is Nearer Reality , New York Times January 7 , 1953 page 58 1997 -- 98 AAA Caribbean , Central
America and South America map Popular Mechanics , March 1943 , Longest Road In The World External links ( edit ) Media related to Pan-American Highway at
Wikimedia Commons Pan-American Highway travel guide from Wikivoyage Geographic data related to Pan-American Highway at OpenStreetMap Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Pan-American_Highway&oldid=838034809 '' Categories : Pan-American Highway Hidden categories : Articles containing
French - language text Articles containing Portuguese - language text Articles containing Spanish - language text Webarchive template wayback links CS1 Spanish
- language sources ( es ) All articles with dead external links Articles with dead external links from March 2018 Articles with permanently dead external links
Pages using div col with deprecated parameters All articles with unsourced statements Articles with
</item 10>

<item 11>
Pan-American Highway
The official route of the Pan-American Highway through Mexico ( where it is known as the Inter-American Highway ) starts at Nuevo Laredo , Tamaulipas ( opposite
Laredo , Texas ) and goes south to Mexico City along Mexican Federal Highway 85 . Later branches were built to the border as follows : Nogales spur -- Mexican
Federal Highway 15 from Mexico City El Paso spur -- Mexican Federal Highway 45 from Highway 85 north of Mexico City to Ciudad Juárez , Chihuahua ) Eagle Pass
spur -- unknown , possibly Mexican Federal Highway 57 from Mexico City to Piedras Negras , Coahuila Pharr spur -- Mexican Federal Highway 40 from Monterrey to
Reynosa , Tamaulipas Brownsville spur -- Mexican Federal Highway 101 from Ciudad Victoria to Matamoros , Tamaulipas From Mexico City to the border with
Guatemala , the highway follows Mexican Federal Highway 190 . Central America ( edit ) Pan-American Highway in Chimaltenango ( Guatemala ) , 2001 .
</item 11>

<item 12>
Pan-American Highway
They barely succeeded in thrashing a passage through the extreme terrain . In 1979 a team led by Mark Smith drove standard production CJ7 - model Jeeps from
South to North , traversing the Gap - with difficulty . In June 1984 , Loren and Patty Upton took 741 days slogging , winching , chopping and digging their way
through the inhospitable jungles of the Darién Gap . One proposed option to bridge the gap is a short ferry link from Colombia to a new ferry port in Panama ,
with an extension of the existing Panama highway that would complete the highway without violating these environmental concerns . Southern section ( edit ) Main
article : Pan-American Highway ( South America ) A Vía PanAm shield sign is sometimes found on routes in South American countries ( such as Chile ) associated
with the Pan-American Highway . Sculpture of a native man standing at the entrance of Fusagasugá , Colombia , over the Highway 40 . Colombia and Venezuela (
edit ) The southern part of the highway begins in northwestern Colombia , from where it follows Colombia Highway 62 to Medellín .
</item 12>

<item 13>
Pan-American Highway
2011 . p. 5 . Archived from the original ( PDF ) on 2012 - 05 - 14 . Retrieved 2012 - 01 - 26 . Jump up ^ `` ' Super corridor ' theories simply updated old idea
'' . The Star Phoenix . August 28 , 2007 . Archived from the original on March 1 , 2015 . Retrieved 2008 - 04 - 15 . Jump up ^ `` Federal Definition '' .
Canamex coalition . Archived from the original on 2008 - 01 - 10 . Jump up ^ `` Datos Viales de Puebla '' ( PDF ) ( in Spanish ) . Dirección General de
Servicios Técnicos , Secretaría de Comunicaciones y Transportes. 2011 . pp. 2 -- 3 . Archived from the original ( PDF ) on 2012 - 05 - 14 . Retrieved 2012 - 03
- 29 .
</item 13>

<item 14>
Pan-American Highway
The first conference regarding construction of the highway occurred on October 5 , 1925 . Finally , on July 29 , 1937 , Argentina , Bolivia , Chile , Colombia ,
Costa Rica , El Salvador , Guatemala , Honduras , Mexico , Nicaragua , Panama , Peru , Canada , and the United States signed the Convention on the Pan-American
Highway , whereby they agreed to speedy construction , by all adequate means . In 1950 , Mexico became the first Latin American country to complete its portion
of the highway . Countries served ( edit ) Map of the Alaska Highway portion ( in red ) of the Pan-American Highway system . The Northern Pan-American Highway
travels through 9 countries : Canada ( unofficial ) United States ( interstate system official ) Mexico Guatemala El Salvador Honduras Nicaragua Costa Rica
Panama The Southern Pan-American Highway travels through 8 countries : Suriname Guyana Venezuela Colombia Ecuador Peru Chile Argentina Important spurs also lead
into 4 countries : Bolivia Brazil Paraguay Uruguay Hemispheric overview ( edit ) The Pan-American Highway system is physically mostly complete and extends in de
facto terms from Prudhoe Bay , Alaska , in North America to the lower reaches of South America .
</item 14>

<item 15>
Pan-American Highway
Other branches probably exist across the center of South America . Almost all Pan-American sections in Gran Buenos Aires are modern and fast main highways West
Access to Buenos Aires Brazil and Uruguay ( edit ) A continuation of the Pan-American Highway to the Brazilian cities of São Paulo and Rio de Janeiro uses a
ferry from Buenos Aires to Colonia in Uruguay and Uruguay Highway 1 to Montevideo . Uruguay Highway 9 and Brazil Highway 471 route to near Pelotas , from where
Brazil Highway 116 leads to Brazilian main cities . Guyana , Suriname and French Guyana ( edit ) The highway does not have official segments to Belize , Guyana
, Suriname and French Guiana , nor to any of the island nations in the Americas . However , highways from Venezuela link to Brazilian Trans - Amazonian highway
that provides a southwest entrance to Guyana , route to the coast , and follow a coastal route through Suriname to French Guiana . West Indies section ( edit )
Plans have been discussed for including the West Indies in the Pan American Highway system . According to these , a system of ferries would be established to
connect terminal points of the highway .
</item 15>

<item 16>
Pan-American Highway
In 2003 , Kevin Sanders , a long - distance rider , broke the Guinness World Record for the fastest traversal of the highway by motorcycle in 34 days . Photo
gallery ( edit ) The northern end of the Pan-American Highway at Deadhorse , Alaska Interstate 25 ( Pan-American Freeway ) approaching the Big I interchange in
Albuquerque , New Mexico , USA Pan-American Highway through San Martin , El Salvador . Another view of the Pan-American Highway in El Salvador . Pan-American
Highway in El Salvador between Lourdes and Santa Ana ; this flat 1.5 km long straight section can be used as an airstrip and it was used during El Salvador
Civil War . Highway in Guanacaste , Costa Rica ( going towards the Nicaraguan border , still many kilometres away . ) Pan-American Highway in Tres Rios , Costa
Rica , right before the toll plaza ( about 337 more km to go until the Panamanian border ) .
</item 16>

<item 17>
Pan-American Highway
Pan-American Highway - wikipedia Pan-American Highway Jump to : navigation , search `` Panamericana '' redirects here . For the film , see Panamericana ( film )
. Not to be confused with CANAMEX Corridor . The Pan-American Highway from Prudhoe Bay , U.S.A. to Quellón , Chile and Ushuaia , Argentina , with official and
unofficial routes shown in South America , and a few selected unofficial routes shown through the United States and Canada as they existed in the early 1960 's
. In 1966 the new U.S. Interstate highway system brought official status to most previously unofficial routes in the lower 48 states . The Pan-American Highway
is a network of roads measuring about 30,000 kilometres ( 19,000 mi ) in total length . Except for a rainforest break of approximately 160 km ( 100 mi ) ,
called the Darién Gap , the road links almost all of the Pacific coastal countries of the Americas in a connected highway system . According to Guinness World
Records , the Pan-American Highway is the world 's longest `` motorable road '' .
</item 17>

<item 18>
Pan-American Highway
The road had formerly ended at Cañita , Panama , 110 miles ( 180 km ) north of its current end . United States government funding was particularly significant
to complete the high - level Bridge of the Americas over the Panama Canal , during the years when the canal was administered by the United States . Belize was
supposedly included in the route at one time , after it switched to driving on the right . Prior to independence , as British Honduras , it was the only Central
American country to drive on the left side of the road . Darién Gap ( edit ) Map of the Darién Gap and the break in the Pan-American Highway between Yaviza ,
Panama and Turbo , Colombia Main article : Darién Gap The Pan-American Highway is interrupted between Panama and Colombia by a 100 km ( 60 mi ) stretch of
marshland known as the Darién Gap . The highway terminates at Turbo , Colombia and Yaviza , Panama . Because of swamps , marshes , and rivers , construction
would be very expensive . Efforts have been made for decades to eliminate the gap in the Pan-American highway , but have been controversial .
</item 18>

<item 19>
Pan-American Highway
Several southern highway termini are claimed to exist , including the cities of Puerto Montt and Quellón in Chile and Ushuaia in Argentina . West and north of
the Darien Gap , it is also known as the Inter-American Highway through Central America and Mexico where it splits into several spurs leading to the Mexico --
US border . The entire Interstate Highway System in the United States has been officially designated part of the Pan American system by the Federal Highway
Administration , although this has never been reflected in any of the official interstate signage . Of the many freeways that make up this very comprehensive
system , there are several that stand out because of their mainly north - south orientation and their links to the main Mexican route and its spurs . These
include the following : Interstate 8 indirectly connects Interstate 19 and its Mexican spur at Nogales with I - 5 and Interstate 15 at San Diego , each of which
leads on separate routes from the latter city towards the Alaska Highway . The north end of I - 5 links indirectly with British Columbia Highway 97 north of the
Canada -- US border . BC 97 becomes the Alaska Highway at Dawson Creek .
</item 19>

<item 20>
Pan-American Highway
In Canada , Ontario Highway 402 and other freeways in the Windsor - Quebec City Corridor can be considered a northeastward extension of this version the NAFTA
superhighway . To the southwest , from western Kentucky to the Mexican border , there is currently no single superhighway yet completed . Pending completion of
I - 69 , the main highway links to Mexico follow parts of US routes 45 and 51 from Kentucky to western Tennessee , I - 155 into Missouri , parts of Interstates
55 and 40 from Missouri to Arkansas , and I - 30 to the Texas stretch of I - 35 that continues to the Mexican border at Laredo , Texas . The incompleted section
of I - 69 south of Kentucky is expected to eventually continue southwestward to the Texas Gulf Coast . It will have a spur linking to the original Pan-American
route through Mexico to Laredo , and additional branches extending to the Mexican spurs that cross the border at Pharr , Texas , and Brownsville , Texas .
Mexico ( edit ) 1933 map of the Inter-American Highway portion of the Pan-American Highway .
</item 20>
=== END ITEM id=585b699d8a0a60cb ===
