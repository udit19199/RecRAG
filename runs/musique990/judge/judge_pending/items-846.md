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

=== ITEM id=7de02963a5a8cb67 ===
Gold sentences and facts:
Sentence 0: Smallville is an American television series developed by writer-producers Alfred Gough and Miles Millar, based on the DC Comics character Superman created by Jerry Siegel and Joe Shuster. The series, initially broadcast by The WB, premiered on October 16, 2001. After "Smallville"s fifth season, The WB and UPN merged to form The CW, the series' later United States broadcaster. "Smallville", which ended its tenth and final season on May 13, 2011, follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman. The first four seasons focus on Clark and his friends in high school. After season five "Smallville" ventures into adult settings, eventually focusing on his career at the "Daily Planet" and introducing other DC comic-book superheroes and villains.
  Fact 0.0: Smallville is an American television series.
  Fact 0.1: Smallville is developed by writer-producers Alfred Gough and Miles Millar.
  Fact 0.2: Smallville is based on the DC Comics character Superman.
  Fact 0.3: Superman was created by Jerry Siegel and Joe Shuster.
  Fact 0.4: Smallville was initially broadcast by The WB.
  Fact 0.5: Smallville premiered on October 16, 2001.
  Fact 0.6: The WB and UPN merged to form The CW after Smallville's fifth season.
  Fact 0.7: The CW is the later United States broadcaster of Smallville.
  Fact 0.8: Smallville ended its tenth and final season on May 13, 2011.
  Fact 0.9: Smallville follows Clark Kent (Tom Welling) in the fictional town of Smallville, Kansas, before he becomes known as Superman.
  Fact 0.10: The first four seasons of Smallville focus on Clark and his friends in high school.
  Fact 0.11: After season five, Smallville ventures into adult settings.
  Fact 0.12: After season five, Smallville eventually focuses on Clark's career at the Daily Planet.
  Fact 0.13: After season five, Smallville introduces other DC comic-book superheroes and villains.
Sentence 1: "Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season, and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
  Fact 1.0: 'Finale' is the title of the two-episode series finale of the superhero television series 'Smallville'.
  Fact 1.1: The Finale episodes are the 21st and 22nd of the 10th season of Smallville.
  Fact 1.2: The Finale episodes are the 216th and 217th episodes of Smallville overall.
  Fact 1.3: The Finale originally aired on The CW in the United States on May 13, 2011.
  Fact 1.4: The first half of the Finale was written by Al Septien and Turi Meyer.
  Fact 1.5: The first half of the Finale was directed by Kevin G. Fair.
  Fact 1.6: The second half of the Finale was written by Kelly Souders and Brian Peterson.
  Fact 1.7: The second half of the Finale was directed by Greg Beeman.

Retrieved items:
<item 1>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) MGM Television White Oak Pictures The Littlefield Company Daniel Wilson Productions, Inc. Release Original network
Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 1>

<item 2>
The One with Monica and Chandler's Wedding
``The One with Monica and Chandler's Wedding ''is a double length episode of the television sitcom Friends. It first aired on May 17, 2001 as the finale of
season seven. It is usually broadcast in a one - hour slot and presented on DVD as one complete episode, but when the episodes are split the two parts are
differentiated by the suffixes Part 1 and Part 2. For his guest appearance, Gary Oldman was nominated for the Primetime Emmy Award for Outstanding Guest Actor
in a Comedy Series.
</item 2>

<item 3>
New York, I Love You XOXO
Gossip Girl follows the lives of a group of young adults coming from a wealthy background. In this final episode, the death of Bart Bass rushes Chuck Bass (Ed
Westwick) to marry Blair Waldorf (Leighton Meester) and the identity of Gossip Girl is revealed. A five - year flash forward takes place and shows the wedding
of Dan Humphrey (Penn Badgley) to Serena van der Woodsen (Blake Lively).
</item 3>

<item 4>
Da Flippity Flop
"Da Flippity Flop" is the nineteenth episode and ninth season finale of "American Dad!", as well as the 152nd episode of the series. The episode aired in the
United States on May 12, 2013, on Fox's Animation Domination lineup. It was written by series co-creator Matt Weitzman and directed by Rodney Clouden.
</item 4>

<item 5>
Star Trek
While the show initially enjoyed high ratings, the average rating of the show at the end of its first season dropped to 52nd out of 94 programs. Unhappy with
the show's ratings, NBC threatened to cancel the show during its second season. The show's fan base, led by Bjo Trimble, conducted an unprecedented letter -
writing campaign, petitioning the network to keep the show on the air. NBC renewed the show, but moved it from primetime to the ``Friday night death slot '',
and substantially reduced its budget. In protest Roddenberry resigned as producer and reduced his direct involvement in Star Trek, which led to Fred Freiberger
becoming producer for the show's third and final season. Despite another letter - writing campaign, NBC cancelled the series after three seasons and 79
episodes.
</item 5>

<item 6>
Highway to Heaven
Highway to Heaven is an American television drama series that ran on NBC from 1984 to 1989. The series aired for five seasons, running a total of 111 episodes.
The series starred Michael Landon as Jonathan Smith, and Victor French—-Landon's co-star from "Little House on the Prairie"-—as Mark Gordon. Jonathan is an
angel who has been stripped of his wings and is now "on probation", sent to Earth. He meets Mark, a retired policeman now bouncing from job to job. At first
distrustful of Jonathan, Mark comes to realize his true nature and is then given a job: to assist Jonathan in helping troubled people on Earth. Jonathan and
Mark are given assignments by "The Boss" (i.e. God), where they are required to use their humanity to help various troubled souls overcome their problems.
</item 6>

<item 7>
Walt Disney anthology television series
The original version of the series premiered on ABC on Wednesday, October 27, 1954. The show was broadcast weekly on one of the Big Three television networks
until 1990, a 36 - year span with only a two - year hiatus from 1984 until 1985. The series was broadcast on Sunday for 25 of those years. From 1991 until 1997,
the series aired infrequently.
</item 7>

<item 8>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Amanda Brugel Composer (s) Adam Taylor Country of origin
United States Original language (s) English No. of seasons No. of episodes 23 (list of episodes) Production Executive producer (s) Bruce Miller Warren
Littlefield Reed Morano Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Production location (s) Toronto, Ontario Hamilton,
Ontario Cambridge, Ontario Vaughan, Ontario Running time 47 -- 63 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White
Oak Pictures MGM Television Release Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present (present) External links Website
</item 8>

<item 9>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R. D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 9>

<item 10>
Broken (Once Upon a Time)
``Broken ''was co-written by co-creators Edward Kitsis and Adam Horowitz, while being directed by V veteran Ralph Hemecker. With the curse broken in the first
season finale, the writers felt that they could now go farther with each of the characters. In an attempt to instill a`` whole different vibe'' into the series,
they envisioned a larger ambition than the previous season. Horowitz explained, ``We have been allowed to do more at the start of the (season). Without
addressing the budget, everybody at the studio is on board with this as a big - canvas show... A lot of it actually is the learning - curve aspect of season 1,
where we figured out what we can do and how to do it well. We learned how to maximize our bang for our buck. The biggest key is time. If we can figure out our
stories far enough in advance, the more time our effects team and department heads will have. ''
</item 10>

<item 11>
Goodbye, Sarah Jane Smith
Goodbye, Sarah Jane Smith is a two-part story of "The Sarah Jane Adventures" which was broadcast on CBBC on 15 and 16 November 2010. It is the sixth and final
story of the fourth series and is also the last to feature the robot dog K9.
</item 11>

<item 12>
The Sopranos (season 6)
The sixth and final season of the HBO drama series "The Sopranos" was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu-ray on December 19, 2006. The second part was released on DVD and Blu-ray on October 23, 2007.
</item 12>

<item 13>
Samurai Jack (season 5)
The fifth season of Samurai Jack is the final season of the animated series. This season of Samurai Jack follows Jack on a journey that concludes his story. It
premiered on the Toonami programming block of Adult Swim on March 11, 2017 and concluded its run on May 20, 2017. The announcement of the season came in
December 2015, eleven years since the series was originally concluded on Cartoon Network. Genndy Tartakovsky, the series' creator, returned as a director,
writer, and storyboarder for this season. The season received universal acclaim from critics, praising it for its more intense and mature tone.
</item 13>

<item 14>
Gavin & Stacey
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes; these were broadcast from 13 May 2007 to 1 January 2010,
comprising three series and two Christmas specials. Initially, the series was shown on BBC Three, but a growing following meant that it was subsequently moved
to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal programming, and were broadcast
on Christmas Day 2009 and New Year's Day 2010.
</item 14>

<item 15>
The Sopranos (season 6)
The sixth and final season of the HBO drama series The Sopranos was broadcast in two parts, the first beginning on March 12, 2006 and ending after twelve
episodes on June 4, 2006. The first of the final nine episodes premiered on April 8, 2007 with the series finale airing on June 10, 2007. The season was
initially meant to consist of twenty episodes, but creator David Chase asked for one more to properly round out the story. The first part was released on DVD in
region 1 on November 7, 2006, and on Blu - ray on December 19, 2006. The second part was released on DVD and Blu - ray on October 23, 2007.
</item 15>

<item 16>
American Idol
A special tribute to Simon Cowell was presented in the finale for his final season with the show. Many figures from the show's past, including Paula Abdul, made
an appearance.
</item 16>

<item 17>
Gemini Division
Gemini Division is an American science fiction series of five- to seven-minute long episodes created by Electric Farm Entertainment which went into production
in March 2008. Based on an original story by Brent Friedman the online series was developed by Joshua Stern. The show currently airs on NBC.com as part of their
online content lineup. The series began August 18, 2008. The series stars Rosario Dawson, who worked with Electric Farm Entertainment on the Webby nominated
cult internet series "Afterworld". J Alex Reed and Duane Loose will be showrunners, while Brent Friedman and Stan Rowgow serve as executive producers. The
writing staff includes Brent Friedman, Andy Black, Lawrence Frank, and Jacqui Zambrano. Stan Rogow is also credited as Director and is presumed to direct a
number of the episodes with the rest being directed by Neal Israel. Web content development is being managed by producers Ben Raab and Deric Hugues web content
producers.
</item 17>

<item 18>
Dan Fitzsimons
Dan Fitzsimons (born February 26, 1969) is an American screenwriter who has written a miniseries and two television movies. He co-wrote the miniseries
"Blackout" (2012) and wrote the TV movie "Desolation Canyon" (2006). He received the story credit for "Ring of Death" (2008) and was an associate producer for
the horror film "The Season" (2008) which was an official selection at Screamfest 2008. Raised in Janesville, Wisconsin, Fitzsimons attended Joseph A. Craig
High School.
</item 18>

<item 19>
Callie Torres
Callie and Arizona have a five - year relationship, ultimately marrying in the seventh season and divorcing in the eleventh season. Callie starts a new
relationship with Penny Blake and leaves to go to New York with her in the twelfth - season finale. Shonda Rhimes spoke on Ramirez's abrupt departure, saying,
``This one was different because it was n't a big planned thing. I had a different plan going and when Sara came in and said, 'I really need to take this
break,' I was lucky that we'd shot the end of the season with her going to New York. ''
</item 19>

<item 20>
The Haves and the Have Nots (TV series)
The Haves and the Have Nots Genre Soap opera Crime thriller Created by Tyler Perry Written by Tyler Perry Directed by Tyler Perry Starring Tika Sumpter Crystal
Fox Tyler Lepley Renee Lawless Aaron O'Connell Peter Parros Angela Robinson Gavin Houston Eva Tamargo John Schneider Jaclyn Betham Shari Headley Allison McAtee
Danielle Deadwyler Brett Davis Jon Chaffin Presilah Nunez Nicholas James Nick Sagar Antoinette Robertson Theme music composer Elvin Ross Country of origin
United States Original language (s) English No. of seasons 6 No. of episodes 138 (list of episodes) Production Executive producer (s) Tyler Perry Ozzie Areu
Mark E. Swinton Will Areu Camera setup Multiple camera Running time 42 minutes Production company (s) Tyler Perry Studios Release Original network Oprah Winfrey
Network Picture format 480i HDTV 1080i Original release May 28, 2013 (2013 - 05 - 28) -- present (present) External links Website Production website
</item 20>

<item 21>
Father Brown (2013 TV series)
Father Brown Genre Detective Based on Father Brown short stories by G.K. Chesterton Developed by Rachel Flowerday Tahsin Guner Starring Mark Williams Sorcha
Cusack Hugo Speer Tom Chambers Nancy Carroll Alex Price Jack Deam John Burton Emer Kenny Theme music composer Debbie Wiseman Opening theme 'Father Brown Theme'
Country of origin United Kingdom Original language (s) English No. of series 6 (seventh commissioned) No. of episodes 70 (list of episodes) Production Executive
producer (s) Will Trotter John Yorke Producer (s) Ceri Meyrick Caroline Slater Cinematography Stuart Biddlecombe Running time 45 -- 50 minutes Production
company (s) BBC Productions Release Original network BBC One (2013 -- present) BBC One HD (2013 -- present) Picture format HDTV 1080i Audio format Stereo
Original release 14 January 2013 (2013 - 01 - 14) -- present External links Website
</item 21>

<item 22>
The Handmaid's Tale (TV series)
The Handmaid's Tale Genre Drama Dystopian fiction Created by Bruce Miller Based on The Handmaid's Tale by Margaret Atwood Starring Elisabeth Moss Joseph Fiennes
Yvonne Strahovski Alexis Bledel Madeline Brewer Ann Dowd O.T. Fagbenle Max Minghella Samira Wiley Composer (s) Adam Taylor Country of origin United States
Original language (s) English No. of seasons No. of episodes 10 (list of episodes) Production Executive producer (s) Bruce Miller Warren Littlefield Reed Morano
Daniel Wilson Fran Sears Ilene Chaiken Producer (s) Margaret Atwood Elisabeth Moss Location (s) Toronto, Ontario Hamilton, Ontario Cambridge, Ontario Running
time 47 -- 60 minutes Production company (s) Daniel Wilson Productions, Inc. The Littlefield Company White Oak Pictures MGM Television Hulu Originals Release
Original network Hulu Original release April 26, 2017 (2017 - 04 - 26) -- present External links Website www.hulu.com/the-handmaids-tale
</item 22>

<item 23>
Shades of Blue (TV series)
In March 2017, the series was renewed for a third season. NBC later announced in April 2018 that this would be the final season, and that it would consist of 10
episodes. The third and final season premiered on June 17, 2018, and the series finale aired on August 19, 2018.
</item 23>

<item 24>
One Tree Hill (season 6)
Season six is the final season for original cast members Chad Michael Murray and Hilarie Burton. Their characters, Lucas and Peyton, leave Tree Hill with their
newborn baby in the finale.
</item 24>

<item 25>
A Touch of Frost
A Touch of Frost is a television detective series produced by Yorkshire Television (later ITV Studios) for ITV from 6 December 1992 until 5 April 2010,
initially based on the Frost novels by R.D. Wingfield. Writing credit for the three episodes in the first 1992 series went to Richard Harris.
</item 25>

<item 26>
The Quarterback (Glee)
``The Quarterback ''is the third episode of the fifth season of the American musical television series Glee, and the ninety - first episode overall. Written by
all three of the show's creators -- Ryan Murphy, Brad Falchuk and Ian Brennan -- and directed by Falchuk, it first aired on Fox in the United States on October
10, 2013. The episode features the death of character Finn Hudson, and a tribute to Finn and to actor Cory Monteith, who played Finn starting with the show's
pilot, and who died on July 13, 2013. The episode's plot centers on the impact Finn's death has on the characters, specifically Kurt Hummel (Chris Colfer), Will
Schuester (Matthew Morrison), Santana Lopez (Naya Rivera), Noah Puckerman (Mark Salling), and Rachel Berry (Lea Michele).
</item 26>

<item 27>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom starting with season 3) is an American comedy - drama television series developed by
Marti Noxon for the American cable network Bravo. Based on the Girlfriends' Guides book series by Vicki Iovine, the series revolves around Abby McCarthy, a self
- help author who finds solace in new friends and adventures as she faces an impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett,
Necar Zadegan and Paul Adelstein co-star. Janeane Garofalo was part of the main cast for the first seven episodes of season 1 before departing the cast. She was
replaced in episode 8 with Alanna Ubach. Retta recurred during the show's second season before being promoted to the main cast at the start of season 3.
</item 27>

<item 28>
24: Legacy
Consisting of 12 episodes, the show follows the life of war hero Eric Carter (Corey Hawkins) using real time method of narration. Miranda Otto plays Rebecca
Ingram, the former head of the now revived Counter Terrorist Unit in Washington, D.C. Set three years after the events of 24: Live Another Day, it adheres to
the real time concept of covering the events of a 24 - hour period and begins and ends at 12: 00 p.m. However, like Live Another Day, there is a 12 - hour time
jump within the final episode.
</item 28>

<item 29>
The Final Testament of the Holy Bible
The Final Testament of the Holy Bible is a novel written by James Frey, published by Gagosian Gallery in 2011. The book is published in the UK by John Murray
with the shortened title "The Final Testament".
</item 29>

<item 30>
Dreamscaperers
"Dreamscaperers" is the nineteenth episode of the first season in the animated series "Gravity Falls". The episode is the first of the two-part season finale,
the second being "Gideon Rises". It was first broadcast on July 12, 2013, on the Disney Channel. It was written by series creator Alex Hirsch, alongside Matt
Chapman and Tim McKeon, and directed by Joe Pitt and John Aoshima. It marks the first appearance of Bill Cipher.
</item 30>

<item 31>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 31>

<item 32>
List of Gavin & Stacey episodes
The show was produced by Baby Cow Productions for BBC Wales. It ran for a total of 20 episodes, broadcast from 13 May 2007 to 1 January 2010, comprising three
series and two Christmas specials. Initially, the series was shown on (now digital - only since 2016) channel BBC Three, but a growing following meant that it
was subsequently moved to BBC Two, and finally BBC One. The last episodes of the final series formed a significant part of the prime time BBC seasonal
programming, and were broadcast on Christmas Day 2009 and New Year's Day 2010.
</item 32>

<item 33>
Can't Pay? We'll Take It Away!
The first series introduces five initial cast members: Paul Bohill, Steve Pinner, Mike Allonby, Terry Jones, and Steve Wood. The day after the broadcast of the
first programme, Allonby died aged 47 at his home in Wales. Both Jones and Wood subsequently only appeared in the first series, with Bohill and Pinner (High
Court Solutions) the only two cast members who went on to appear in series two. The first three episodes became the most watched programme on the channel that
week, with episodes four and five placing at second and third, respectively.
</item 33>

<item 34>
McLeod's Daughters (season 5)
In the fifth season finale, Tess has a recurring dream about Nick. Meanwhile, Stevie tries to put off her feelings about Alex, but ca n't do it anymore, so she
goes to lay it on the line. Alex and Sandra, however, suffer from Harry's dismissal of them and the moving on Nick, and the two end up in the shack Harry wants
renovated to lure Sally back. The shack catches on fire and Stevie is there to save them, but the timing for Alex is n't right for Stevie to tell him her
feelings. And, Jodi gets the DNA results back - she is Jack McLeod's daughter, but when she goes to tell Tess, Tess is sleeping. The two do not notice that
Nick's watch has started to tick again.
</item 34>

<item 35>
The Finale (Seinfeld)
``The Finale ''is the two - part series finale of the American sitcom Seinfeld. They are the 179th and 180th episodes of the show and the 23rd and 24th episodes
of the ninth season. It aired on NBC May 14, 1998 to an audience of 76 million viewers. Its initial running time was 1 hour and 15 minutes.
</item 35>

<item 36>
Studio 60 on the Sunset Strip
The series takes place behind the scenes of a live sketch comedy show (also called "Studio 60 on the Sunset Strip" or "Studio 60") on the fictional television
network NBS (National Broadcasting System), whose format is similar to that of NBC's "Saturday Night Live". National Broadcasting System is owned by the TMG
Corporation. The show-within-a-show is run by executive producers Matt Albie (Matthew Perry) and Danny Tripp (Bradley Whitford). Matt serves as the head writer
and Danny produces the show.
</item 36>

<item 37>
The Invitations
"The Invitations" is the 22nd and final episode of the seventh season of "Seinfeld" and the 134th overall episode. It originally aired on May 16, 1996, and is
notable as being the last episode written by co-creator Larry David before he left the series at the end of this season. He did return, however, to write the
series finale in 1998. This episode was directed by Andy Ackerman.
</item 37>

<item 38>
Girlfriends' Guide to Divorce
Girlfriends' Guide to Divorce (also known as Girlfriends' Guide to Freedom in season 3, Girlfriends' Guide to Bossing Up in season 4, and Girlfriends' Guide to
Ever After in season 5) is an American comedy-drama television series developed by Marti Noxon for the American cable network Bravo. Based on the "Girlfriends'
Guides" book series by Vicki Iovine, the series revolves around Abby McCarthy, a self-help author who finds solace in new friends and adventures as she faces an
impending divorce. Lisa Edelstein portrays the main character Abby. Beau Garrett and Necar Zadegan co-star. Janeane Garofalo was part of the main cast for the
first seven episodes of season 1 before departing the cast. She was replaced in episode 8 with Alanna Ubach. Paul Adelstein co-starred as a main cast member for
the first two seasons, before being reduced to a recurring character for the third and fifth seasons. Retta recurred during the show's second season before
being promoted to the main cast at the start of season 3.
</item 38>

<item 39>
That Was Then
That Was Then is an American drama series that was broadcast on ABC in 2002. It was cancelled after only two episodes had aired.
</item 39>

<item 40>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 40>

<item 41>
Finale (Smallville)
"Finale" is the title of the two-episode series finale of the superhero television series "Smallville". The episodes are the 21st and 22nd of the 10th season,
and the 216th and 217th episodes overall. The finale originally aired on The CW in the United States on May 13, 2011. The first half was written by Al Septien
and Turi Meyer, and directed by Kevin G. Fair, and the second half was written by Kelly Souders and Brian Peterson, and directed by Greg Beeman.
</item 41>

<item 42>
Aaron Spelling
Aaron Spelling (April 22, 1923 – June 23, 2006) was an American film and television producer. Some of his works include the TV programs Charlie's Angels
(1976–81), The Love Boat (1977–86), Hart to Hart (1979–84), Dynasty (1981–89), Beverly Hills, 90210 (1990–2000), 7th Heaven (1996–2007), and Charmed
(1998–2006). He also served as producer of Mod Squad (1968-1973), The Rookies (1972-1976), and Sunset Beach (1997-1999).
</item 42>

<item 43>
True Blood (season 7)
The seventh and final season of the HBO supernatural drama series True Blood premiered on June 22, 2014 and contained ten episodes. The season was ordered on
July 15, 2013. At the beginning of September it was announced that it would be the final season. The season was preceded by a farewell special entitled
``Farewell to Bon Temps '', in which executive producers Alan Ball and Brian Buckner united with various cast members to reminisce about the series and gave a
special preview of the final season.
</item 43>

<item 44>
Family Guy (season 7)
Family Guy's seventh season first aired on the Fox network in sixteen episodes from September 28, 2008 to May 17, 2009 before being released as two DVD box sets
and syndicated. The animated television series follows the dysfunctional Griffin family (father Peter, mother Lois, daughter Meg, son Chris, baby Stewie and
their anthropomorphic dog Brian), who reside in the town of Quahog. The show features the voices of series creator Seth MacFarlane, Alex Borstein, Seth Green,
and Mila Kunis in the roles of the Griffin family. The executive producers for the seventh season were MacFarlane, Danny Smith, David Goodman and Chris
Sheridan. Goodman and Sheridan served as showrunners for season seven.
</item 44>

<item 45>
The Office (American TV series)
Jim and Pam marry and have a baby named Cecelia Marie Halpert. Meanwhile, Andy and Erin develop mutual interest in one another, but find their inherent
awkwardness inhibits his attempts to ask her out on a date. Rumors of bankruptcy begin to surround Dunder Mifflin, and by Christmas, Wallace announces to the
branch that Dunder Mifflin has accepted a buyout from Sabre Corporation, a printer company. While Wallace and other executives are let go, the Scranton office
survives due to its relative success within the company, and Michael Scott is now the highest level employee at Dunder Mifflin.  In the season finale, Dwight
buys the office park. Michael agrees to make an announcement to the press regarding a case of faulty printers. When Jo Bennet, Sabre CEO, asks how she can repay
him, Michael responds that she could bring Holly back to the Scranton branch.
</item 45>

<item 46>
The Wire
The Wire Intertitle from season 2 Genre Crime drama Serial drama Created by David Simon Starring see List of The Wire characters Theme music composer Tom Waits
Opening theme ``Way Down in the Hole ''by The Blind Boys of Alabama (season 1) Tom Waits (season 2) The Neville Brothers (season 3) DoMaJe (season 4) Steve
Earle (season 5) Ending theme`` The Fall'' by Blake Leyh Country of origin United States Original language (s) English No. of seasons 5 No. of episodes 60 (list
of episodes) Production Executive producer (s) David Simon Robert F. Colesberry Nina Kostroff Noble Producer (s) Karen L. Thorson Ed Burns Joe Chappelle George
Pelecanos Eric Overmyer Location (s) Baltimore, Maryland Camera setup Single - camera Running time 55 -- 60 minutes 93 minutes (series finale) Production
company (s) Blown Deadline Productions HBO Distributor Warner Bros.
</item 46>

<item 47>
Julie (TV series)
Julie is an American sitcom starring Julie Andrews which aired on ABC from May 30 to July 4, 1992. Blake Edwards, then Andrews' husband, was the director and
executive producer of the series.
</item 47>

<item 48>
Lost (TV series)
For example, scenes set in a Sydney Airport were filmed at the Hawaii Convention Center, while a World War II-era bunker was used as both an Iraqi Republican
Guard installation and a Dharma Initiative research station. Scenes set in Germany during the winter were filmed at the Bernice P. Bishop Museum, with crushed
ice scattered everywhere to create snow and Russian storeshop and automobile signs on the street. Several scenes in the Season 3 finale, "Through the Looking
Glass", were shot in Los Angeles, including a hospital set borrowed from Grey's Anatomy. Two scenes during season four were filmed in London because Alan Dale,
who portrays Widmore, was at the time performing in the musical Spamalot and was unable to travel to Hawaii. Extensive archives of filming locations are tracked
at a repository at the Lost Virtual Tour.
</item 48>

<item 49>
Who's the Boss?
By the fall of 1990, with Samantha beginning college and Jonathan in high school, Who's the Boss?, like other series getting on in years, added a new younger
cast member. Producers brought in five - year - old Billy (Jonathan Halyalkar), a kid from the Micellis' old Brooklyn neighborhood, whose grandmother left Billy
in Tony's care. He moved in with the Bower family in season 7. Billy was a comic foil to Tony, but also attempted to get into the mix in other characters'
storylines. He only lasted that season, however. In the E! True Hollywood Story about the series, Katherine Helmond remarked that Halyalkar was a gifted
performer, but had difficulty catching up to the pace of the acting and timing the senior cast members had long established with each other. He was written out
of the show at the end of the season. In the beginning of season 8, it was briefly explained that Billy had gone to live with another foster family.
</item 49>

<item 50>
List of Star Trek composers and music
Composer Movie score Series theme Incidental music Paul Baillargeon Deep Space Nine, Voyager, Enterprise David Bell Deep Space Nine, Voyager, Enterprise Velton
Ray Bunch Enterprise Jay Chattaway The Next Generation, Deep Space Nine, Voyager, Enterprise Alexander Courage Star Trek: The Original Series The Original
Series George Duning The Original Series Cliff Eidelman Star Trek VI: The Undiscovered Country Gerald Fried The Original Series, including the famous ``Star
Trek fight music ''introduced in the episode`` Amok Time'' Michael Giacchino Star Trek Star Trek Into Darkness Star Trek Beyond Jerry Goldsmith Star Trek: The
Motion Picture Star Trek V: The Final Frontier Star Trek: First Contact (with son Joel) Star Trek: Insurrection Star Trek: Nemesis The Next Generation Voyager
James Horner Star Trek II: The Wrath of Khan Star Trek III: The Search for Spock Ron Jones The Next Generation Sol Kaplan The Original Series, including the
well - regarded score for the episode ``The Doomsday Machine ''.
</item 50>
=== END ITEM id=7de02963a5a8cb67 ===

=== ITEM id=0762e63186da3c04 ===
Gold sentences and facts:
Sentence 0: Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The film was one of the very first movies with Claudia Cardinale in a leading role.
  Fact 0.0: Tre straniere a Roma, also known as 'Three Strangers in Rome', is a 1958 Italian romantic comedy film.
  Fact 0.1: Tre straniere a Roma was directed by Claudio Gora.
  Fact 0.2: Tre straniere a Roma stars Claudia Cardinale.
  Fact 0.3: Tre straniere a Roma was one of the very first movies with Claudia Cardinale in a leading role.
Sentence 1: Claudia Cardinale was born Claude Joséphine Rose Cardinale in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia, on 15 April 1938. Her mother, Yolande Greco, was born in Tunisia to Sicilian emigrants from Trapani. Her maternal grandparents had a small shipbuilding firm in Trapani, but later settled in La Goulette, where a large Italian community existed. Her father, Francesco Cardinale, was a railway worker, born in Gela, Sicily. Her native languages were French, Tunisian Arabic, and the Sicilian language of her parents. She did not learn to speak Italian until she had already begun to be cast for Italian films.
  Fact 1.0: Claudia Cardinale was born Claude Joséphine Rose Cardinale.
  Fact 1.1: Claudia Cardinale was born in La Goulette, a neighborhood of Tunis, French protectorate of Tunisia.
  Fact 1.2: Claudia Cardinale was born on 15 April 1938.
  Fact 1.3: Claudia Cardinale's mother, Yolande Greco, was born in Tunisia.
  Fact 1.4: Yolande Greco was born to Sicilian emigrants from Trapani.
  Fact 1.5: Claudia Cardinale's maternal grandparents had a small shipbuilding firm in Trapani.
  Fact 1.6: Claudia Cardinale's maternal grandparents later settled in La Goulette, where a large Italian community existed.
  Fact 1.7: Claudia Cardinale's father, Francesco Cardinale, was a railway worker.
  Fact 1.8: Francesco Cardinale was born in Gela, Sicily.
  Fact 1.9: Claudia Cardinale's native languages were French, Tunisian Arabic, and the Sicilian language of her parents.
  Fact 1.10: Claudia Cardinale did not learn to speak Italian until she had already begun to be cast for Italian films.

Retrieved items:
<item 1>
Beginners
"Beginners" premiered at the 2010 Toronto International Film Festival, where the "Los Angeles Times" heralded it as a "heady, heartfelt film" with a cast who
have "a strong sense of responsibility to their real-world counterparts". Christopher Plummer received numerous accolades, including the 2011 Academy Award for
Best Supporting Actor, for his performance.
</item 1>

<item 2>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 2>

<item 3>
Three Strangers in Rome
Tre straniere a Roma, also known as "Three Strangers in Rome", is a 1958 Italian romantic comedy film directed by Claudio Gora starring Claudia Cardinale. The
film was one of the very first movies with Claudia Cardinale in a leading role.
</item 3>

<item 4>
The Tattooed Stranger
The Tattooed Stranger is a 1950 American crime film noir shot on location in New York City, directed by Edward Montagne, and starring John Miles, Patricia Barry
(listed as Patricia White in the credits), Walter Kinsella and Frank Tweddell. The picture was one of the first films featuring Jack Lord, who went on to star
in the television series "Hawaii Five-O". It was John Miles' final film appearance.
</item 4>

<item 5>
Jacob Berger
After studying at the Tisch School of the Arts at New York University and a first short film titled "A Name for Her Desire", Jacob Berger filmed his first
full-length motion picture, "Angels", in Barcelona, with Steve Weber, Belinda Becker, Féodor Atkine and Angela Molina. The film was presented for official
competition at the Berlin International Film Festival in 1990.
</item 5>

<item 6>
Will Our Heroes Be Able to Find Their Friend Who Has Mysteriously Disappeared in Africa?
Riusciranno i nostri eroi a ritrovare l'amico misteriosamente scomparso in Africa?, internationally released as Will Our Heroes Be Able to Find Their Friend Who
Has Mysteriously Disappeared in Africa?, is a 1968 Italian comedy film directed by Ettore Scola. Production of the film started in 1965, with the working title
"Mister Sabatini, suppongo" ("Mister Sabatini, I suppose"). It inaugurated in Italy a brief vogue of kilometric titles.
</item 6>

<item 7>
Juliet of the Spirits
Juliet of the Spirits () is a 1965 Italian-French fantasy comedy-drama film directed by Federico Fellini and starring Giulietta Masina, Sandra Milo, Mario Pisu,
Valentina Cortese, and Valeska Gert. The film is about the visions, memories, and mysticism of a middle-aged woman that help her find the strength to leave her
philandering husband. The film uses "caricatural types and dream situations to represent a psychic landscape." It was Fellini's first feature-length color film,
but followed his use of color in "The Temptation of Doctor Antonio" episode in the portmanteau film "Boccaccio '70" (1962). "Juliet of the Spirits" won a Golden
Globe Award for Best Foreign Language Film in 1966.
</item 7>

<item 8>
Locate Triulzi railway station
Locate Triulzi railway station is a railway station in Italy. Located on the Milan–Genoa railway, it serves the municipality of Locate di Triulzi.
</item 8>

<item 9>
Marina Giordana
Marina began her acting career with a role in the Italian comedy "Che notte quella notte!" (1976) and the little-known film "Quella strana voglia d'amare"
(1977) but her best-known film is the gritty crime thriller "La belva col mitra" (a.k.a. "The Beast With a Gun") from 1977, starring Helmut Berger and Marisa
Mell.
</item 9>

<item 10>
Trevi Fountain
The Trevi Fountain () is a fountain in the Trevi district in Rome, Italy, designed by Italian architect Nicola Salvi and completed by Giuseppe Pannini and
several others. Standing high and wide, it is the largest Baroque fountain in the city and the most famous fountain in the world. The fountain has appeared in
several notable films, including "Roman Holiday", Federico Fellini's "La Dolce Vita", the eponymous "Three Coins in the Fountain", "The Lizzie McGuire Movie",
and "Sabrina Goes to Rome".
</item 10>

<item 11>
Mezzanotte d'amore
Mezzanotte d'amore (Italian for "Midnight of love") is a 1970 Italian musicarello film directed by Ettore Maria Fizzarotti and starring Al Bano and Romina
Power. It is the sequel of "Il suo nome è Donna Rosa".
</item 11>

<item 12>
Strange Planet
Strange Planet is a 1999 Australian comedy directed by Emma-Kate Croghan and starring Claudia Karvan. It was Croghan's follow up to "Love and Other
Catastrophes" and used many of the same cast and crew.
</item 12>

<item 13>
Seven Slaves Against the World
Seven Slaves Against the World (Italian: "Gli schiavi più forti del mondo"; also known as Seven Slaves Against Rome) is a 1964 Italian sword-and-sandal
adventure film, directed by Michele Lupo, produced by Elio Scardamaglia, written by Lupo and Roberto Gianviti and starring Roger Browne, Gordon Mitchell and
Arnaldo Fabrizio. First released in Italy in 1964, it premiered in New York City, United States on August 18, 1965.
</item 13>

<item 14>
Three Coins in the Fountain (film)
Upon its theatrical release, the film received generally positive reviews, particularly for its color and CinemaScope wide - screen cinematography of Italian
filming locations. In his review in The New York Times, Bosley Crowther wrote, ``Three Coins in the Fountain is quite clearly a film in which the locale comes
first. However, the nonsense of its fable tumbles nicely within the picture frame. ''Crowther underscored the film's visual appeal to the audiences of his time.
</item 14>

<item 15>
Trotta (film)
Trotta is a 1971 West German film directed by Johannes Schaaf. It is based on the 1938 novel "Die Kapuzinergruft" ("The Emperor's Tomb") by Austrian author
Joseph Roth. It was chosen as West Germany's official submission to the 45th Academy Awards for Best Foreign Language Film, but did not manage to receive a
nomination. It was also entered into the 1972 Cannes Film Festival.
</item 15>

<item 16>
Path of Hope
Path of Hope () is a 1950 Italian language drama film directed by Pietro Germi that belongs to the Italian neorealism film movement. It is based on Nino Di
Maria's novel "Cuori negli abissi". Federico Fellini co-wrote the script.
</item 16>

<item 17>
Perfect Strangers (TV series)
The start of season 3 in fall 1987 found Larry and Balki in a new, larger apartment where Balki had his own room instead of sleeping on a fold - out sofa.
External shots clearly depict a new apartment building. According to season 6, episode 13, Larry and Balki's address is 711 Coldwell Street, Apt # 209, Chicago,
Illinois. The characters never made reference to the move, and Jennifer and Mary Anne were still co-tenants in the new surroundings.
</item 17>

<item 18>
Jesse Stone: Lost in Paradise
Tom Selleck as Jesse Stone Mackenzie Foy as Jenny Luke Perry as Richard, the ``Boston Ripper ''Leslie Hope as Lt. Sydney Greenstreet William Devane as Dr. Dix
William Sadler as Gino Fish Amelia Rose Blaire as Charlotte / Amelia Hope Gloria Reuben as Thelma Gleffey Al Sapienza as Bruce Davies Tara Yelland as Mavis
Davies Alex Carter as Detective Dan Leary Christine Tizzard as Amanda Kohl Sudduth as Luther`` Suitcase'' Simpson Kerri Smith as Sister Mary John Ned the Dog as
Steve
</item 18>

<item 19>
The Night in Lisbon
The Night in Lisbon () is a novel by Erich Maria Remarque published in 1962. It revolves around the plight of two German refugees in the opening months of World
War II. One of the refugees relates their story during the course of a single night in Lisbon in 1942. The story he recounts is mainly a romantic one, and also
contains a lot of action with arrests, escapes and near-misses. The novel is realistic, Remarque was himself a German refugee (although the novel is fictional
and only loosely based on the experience of Remarque's friend, novelist Hans Habe), and provides insight into refugee life in Europe during the early days of
the war. The book completed what was known as Remarque’s "emigre trilogy" along with "Flotsam" and "Arch of Triumph". It was Remarque's last completed work.
</item 19>

<item 20>
Strangers No More
Strangers No More is a 2010 short documentary film about a school in Tel Aviv, Israel, where children from 48 different countries and diverse backgrounds come
together to learn. The parents of these children are among over 300,000 transnational migrant workers who have arrived in Israel—some with government
authorization and others undocumented.
</item 20>
=== END ITEM id=0762e63186da3c04 ===
