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

=== ITEM id=4adda1b96ec27900 ===
Gold sentences and facts:
Sentence 0: Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow Never Dies ( 1997 ) .
  Fact 0.0: Geoffrey Dyson Palmer, OBE, was born on 4 June 1927.
  Fact 0.1: Geoffrey Dyson Palmer holds the OBE honour.
  Fact 0.2: Geoffrey Dyson Palmer is an English actor.
  Fact 0.3: Geoffrey Dyson Palmer is known for his roles in British television sitcoms.
  Fact 0.4: Geoffrey Dyson Palmer played Jimmy Anderson in The Fall and Rise of Reginald Perrin, which aired from 1976 to 1979.
  Fact 0.5: Geoffrey Dyson Palmer played Ben Parkinson in Butterflies, which aired from 1978 to 1983.
  Fact 0.6: Geoffrey Dyson Palmer played Lionel Hardcastle in As Time Goes By, which aired from 1992 to 2005.
  Fact 0.7: Geoffrey Dyson Palmer's film appearances include A Fish Called Wanda (1988).
  Fact 0.8: Geoffrey Dyson Palmer's film appearances include The Madness of King George (1994).
  Fact 0.9: Geoffrey Dyson Palmer's film appearances include Mrs. Brown (1997).
  Fact 0.10: Geoffrey Dyson Palmer's film appearances include Tomorrow Never Dies (1997).

Retrieved items:
<item 1>
The Black Stallion (film)
Napoleon was portrayed by Junior , who previously appeared in National Lampoon 's Animal House as Trooper , Niedermeyer 's horse . Awards and honors ( edit )
Academy Awards ( edit ) The film received two nominations for the Academy Awards : Mickey Rooney was nominated for Best Actor in a Supporting Role . Robert
Dalva was nominated for Best Film Editing . In addition , Alan Splet was awarded with a Special Achievement Award for sound editing . Golden Globe Awards ( edit
) Carmine Coppola was nominated for Best Original Score at the Golden Globe Awards . He later won the award in this category for his score of Apocalypse Now .
British Academy Awards ( edit ) Caleb Deschanel was nominated for Best Cinematography by the British Academy of Film and Television Arts Awards . La film
Critics Awards ( edit ) The film received two awards from the Los Angeles Film Critics Association Awards for Best Cinematography ( Caleb Deschanel ) and Best
Music ( Carmine Coppola ) . Others ( edit ) The film also won the 1979 National Society of Film Critics award for Best Cinematography .
</item 1>

<item 2>
Robbie Coltrane
He played the part of Falstaff in Kenneth Branagh 's Henry V ( 1989 ) He co-starred with Eric Idle in Nuns on the Run ( 1990 ) , and played the Pope in The Pope
Must Die ( 1991 ) . He also played a would - be private detective obsessed with Humphrey Bogart in the TV play The Bogie Man . His roles continued in the 1990s
with the TV series Cracker ( 1993 -- 1996 , returning in 2006 for a one - off special ) , in which he starred as forensic psychologist Dr. Edward `` Fitz ''
Fitzgerald . The role won him three BAFTA awards . Roles in bigger films followed ; the James Bond films GoldenEye ( 1995 ) and The World Is Not Enough ( 1999 )
, a supporting role in From Hell ( 2001 ) , as well as half - giant Rubeus Hagrid in the Harry Potter films ( 2001 -- 2011 ) . J.K.
</item 2>

<item 3>
Ian Charleson played Hamlet in Richard Eyre’s Olivier Theatre production from 9 October to 13 November 1989, replacing Daniel Day-Lewis. Seriously ill with
AIDS, he died eight weeks after his final performance. Ian McKellen called his acclaimed portrayal “the perfect Hamlet,” and critics also hailed it as
definitive. In 1994, Niel Armfield directed a celebrated Belvoir Street Theatre production in Sydney, starring Richard Roxburgh as Hamlet, Geoffrey Rush as
Horatio
</item 3>

<item 4>
Geoffrey Palmer (actor)
Geoffrey Palmer ( actor ) - wikipedia Geoffrey Palmer ( actor ) Jump to : navigation , search Geoffrey Palmer OBE Palmer performing at A Breath of Fresh Air ,
June 2008 ( 1927 - 06 - 04 ) 4 June 1927 ( age 90 ) London , England Occupation Actor Years active 1958 -- present Spouse ( s ) Sally Green ( m . 1963 )
Children 2 , including Charles Palmer Geoffrey Dyson Palmer , OBE ( born 4 June 1927 ) is an English actor known for his roles in British television sitcoms
playing Jimmy Anderson in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) , Ben Parkinson in Butterflies ( 1978 -- 83 ) and Lionel Hardcastle in As Time
Goes By ( 1992 -- 2005 ) . His film appearances include A Fish Called Wanda ( 1988 ) , The Madness of King George ( 1994 ) , Mrs. Brown ( 1997 ) , and Tomorrow
Never Dies ( 1997 ) .
</item 4>

<item 5>
Geoffrey Palmer (actor)
( 1973 ) as Examinator Doctor / Basil Keyes The Battle of Billy 's Pond ( 1976 ) - First Policeman The Outsider ( 1979 ) as Colonel Wyndham The Honorary Consul
( 1983 ) as Belfrage : British Ambassador A Zed & Two Noughts ( 1985 ) as Fallast Clockwise ( 1986 ) as Headmaster A Fish Called Wanda ( 1988 ) as Judge Hawks (
1988 ) as SAAB Salesman The Madness of King George ( 1994 ) as Warren Mrs. Brown ( 1997 ) as Henry Ponsonby Tomorrow Never Dies ( 1997 ) as Admiral Roebuck
Stiff Upper Lips ( 1998 ) as His Butler 's Voice Anna and the King ( 1999 ) as Lord John Bradley Rat ( 2000 ) as The Doctor Peter Pan ( 2003 ) as Sir Edward
Quiller Couch Picadilly Jim ( 2005 ) - Bayliss The Pink Panther 2 ( 2009 ) as Joubert W.E. ( 2011 ) as Stanley Baldwin Lost Christmas ( 2011 ) as Dr.
</item 5>

<item 6>
Gina Tognoni
The two were married May 16 , 2009 . Filmography ( edit ) List of acting performances in film and television Year Title Role Notes 1995 -- 2001 , 2002 , 2010 --
2011 One Life to Live Kelly Cramer Series regular 2002 Pride & Loyalty Stephanie 2003 Fastlane Gabriella Episode : `` Iced '' 2003 This Time Around Cara Cabot
Television film 2003 Phenomenon II Officer Claire Television film 2004 -- 2009 Guiding Light Dinah Marler Series regular 2005 Law & Order : Special Victims Unit
Officer Kristen Vaill Episode : `` Goliath '' 2005 Art Barbara Short film 2006 The Sopranos Catherine Lipman Episode : `` The Fleshy Part of the Thigh '' 2009
Venice : The Series Sami Nelson Web series 2011 In the Family Nurse Jackson 2014 -- present The Young and the Restless Phyllis Summers Series regular Awards and
nominations ( edit ) List of acting awards and nominations Year Award Title Result Ref .
</item 6>

<item 7>
Geoffrey Dyson Palmer (1927–2020) was an English actor, educated at Highgate School and appointed OBE in 2004. He became known for sitcom roles as Jimmy
Anderson in *The Fall and Rise of Reginald Perrin*, Ben Parkinson in *Butterflies*, and Lionel Hardcastle in *As Time Goes By*, opposite Judi Dench. His films
included *A Fish Called Wanda*, *The Madness of King George*, *Mrs. Brown
</item 7>

<item 8>
Robbie Coltrane
) Bill Nighy ( 2004 ) Rhys Ifans ( 2005 ) Mark Rylance ( 2006 ) Jim Broadbent ( 2007 ) Andrew Garfield ( 2008 ) Stephen Dillane ( 2009 ) Kenneth Branagh ( 2010
) Daniel Rigby ( 2011 ) Dominic West ( 2012 ) Ben Whishaw ( 2013 ) Sean Harris ( 2014 ) Jason Watkins ( 2015 ) Mark Rylance ( 2016 ) Adeel Akhtar ( 2017 ) VIAF
: 107686124 LCCN : no95038681 ISNI : 0000 0001 1002 5330 GND : 140684794 SUDOC : 110194942 BNF : cb14031105k ( data ) SNAC : w6320rb1 Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Robbie_Coltrane&oldid=822199192 '' Categories : 21st - century Scottish male actors 1950 births Living people Alumni
of the University of Edinburgh BAFTA winners ( people ) Alumni of the Glasgow School of Art The
</item 8>

<item 9>
Robbie Coltrane
Conway `` A Matter of Principle '' 1982 Sin on Saturday 1982 Five Go Mad in Dorset Female shopkeeper / Male gypsy Season 1 , Episode 1 of The Comic Strip
Presents Are You Being Served Dynamite - truck driver on CB Radio `` Calling All Customers '' Alfresco various 1984 The Young Ones Doctor in Episode `` Bambi ''
, Bouncer in Episode `` Oil '' Blackadder the Third Samuel Johnson `` Ink and Incapability '' Tutti Frutti Danny McGlone Nominated -- British Academy Television
Award for Best Actor 1988 Blackadder 's Christmas Carol The Spirit of Christmas 1989 The Robbie Coltrane Special LWT comedy Special 1990 Danny Champion of the
World Victor Hazell 1991 Screen One Psychiatrist Liam Kane `` Alive And Kicking '' 1993 The Legend of Lochnagar The old man TV film , voice 1993 -- 1995 2006
Cracker Dr.
</item 9>

<item 10>
Geoffrey Palmer (actor)
Terence `` A Surfeit of H2O '' ( 1965 ) as Martin Smythe The Saint : `` The Rough Diamonds '' ( 1963 ) as Pete Ferguson Gideon 's Way ( TV Series ) `` The Alibi
Man '' ( 1965 ) as Jeff Grant The Baron : `` Masquerade '' ( 1966 ) as Anstruther `` The Killing '' ( 1966 ) as Anstuther The Wednesday Play : Cathy Come Home (
1966 ) as Property Agent Mrs Thursday ( 1966 ) as Henry Baxter Doctor Who : Doctor Who and the Silurians ( 1970 ) as Masters The Mutants ( 1972 ) as
Administrator `` Voyage of the Damned '' ( 2007 ) as Captain Hardaker Colditz ( 1972 ) as Doc The Fall and Rise of Reginald Perrin ( 1976 -- 1979 ) as Jimmy
Anderson Butterflies ( 1978 -- 1983 ) as Ben Parkinson The Professionals ( 1978 ) as Sinclair in `` Where The Jungle Ends '' Fawlty Towers : `` The Kipper and
the Corpse '' ( 1979 ) as Dr.
</item 10>

<item 11>
Sing (2016 American film)
Scarlett Johansson as Ash , a teenage porcupine punk rocker who takes part in an alternative - rock music duo with her boyfriend Lance . John C. Reilly as Eddie
Noodleman , a sheep and Buster 's friend who doubts the future of the theater . Tori Kelly as Meena , a teenage elephant with an exquisite singing voice and
severe stage fright . Taron Egerton as Johnny , a teenage gorilla who wants to sing , though his father would rather have him follow his criminal footsteps .
Jennifer Saunders as Nana Noodleman , a sheep and Eddie 's grandmother who was a singer in her glory days . Jennifer Hudson as Young Nana Garth Jennings as Miss
Crawly , an elderly iguana with a glass eye who is Buster 's administrative assistant . Peter Serafinowicz as Big Daddy , a gorilla gang leader who wants his
son Johnny to follow in his crime business . Nick Kroll as Gunter , a passionate dancing pig who is partnered with Rosita for the show . Beck Bennett as Lance ,
a porcupine and Ash 's boyfriend .
</item 11>

<item 12>
Robbie Coltrane
South Atlantic Raiders GLC : The Carnage Continues ... The Pope Must Die Detectives on the Edge of a Nervous Breakdown Churchill : The Hollywood Years The Hunt
for Tony Blair Related articles Bad News Bad News ( album ) Bootleg 20th Century Coyote French and Saunders BAFTA TV Award for Best Actor Paul Rogers ( 1955 )
Peter Cushing ( 1956 ) Michael Gough ( 1957 ) Michael Hordern ( 1958 ) Donald Pleasence ( 1959 ) Patrick McGoohan ( 1960 ) Lee Montague ( 1961 ) Rupert Davies (
1962 ) Harry H. Corbett ( 1963 ) Alan Badel ( 1964 ) Patrick Wymark ( 1965 ) Alan Badel ( 1966 ) Warren Mitchell ( 1967 ) Eric Porter ( 1968 ) Roy Dotrice (
1969 ) Edward Woodward ( 1970 ) Keith Michell ( 1971 ) John Le Mesurier ( 1972 ) Anthony Hopkins ( 1973 ) Frank Finlay ( 1974 ) Peter Barkworth ( 1975 ) John
Hurt ( 1976 ) Derek Jacobi (
</item 12>

<item 13>
Geoffrey Palmer (actor)
as Lord Scarman The Long Walk to Finchley ( 2008 ) ; as John Crowder Agatha Christie 's Poirot : `` The Clocks '' ( 2009 ) as Vice Admiral Hamling Grandpa in My
Pocket `` Captain Dumbletwit 's Toughest Mission Yet ! '' ( 2010 ) as Grandad Gillbert Rev `` Christmas Special '' Series 2 , episode 7 ( 2011 ) as Martin Henry
IV , Part II ( 2012 ) ; as Lord Chief Justice Royal Variety Performance ( 2014 ) ; as the announcer ( voice - only ) Film ( edit ) A Prize of Arms ( 1962 ) as
Cpl . Myers Incident at Midnight ( 1963 ) as Dr. Tanfield Ring of Spies ( 1964 ) as Police Officer ( uncredited ) Cast a Giant Shadow ( 1966 ) as David (
uncredited ) O Lucky Man !
</item 13>

<item 14>
49th Academy Awards
Lillian Lillian Hellman Presenter of the Documentary Awards Diamond , Neil Neil Diamond Presenter of the award for Best Original Song Mailer , Norman Norman
Mailer Presenter of the Writing Awards Moreau , Jeanne Jeanne Moreau Presenter of the award for Best Director Dobson , Tamara Tamara Dobson Presenter of the
award for Best Costume Design Ullmann , Liv Liv Ullmann Presenter of the award for Best Actor Fletcher , Louise Louise Fletcher Presenter of the award for Best
Actress Nicholson , Jack Jack Nicholson Presenter of the award for Best Picture Performers ( edit ) Name Role Performed Conti , Bill Bill Conti Musical arranger
and conductor Orchestral Ann - Margret , Ann - Margret Performer `` Magic Circle ( It All Started in Someone 's Head ) `` Albert , Edward Edward Albert
Performer `` A World That Never Was '' from Half a House Vereen , Ben Ben Vereen Performer `` Gonna Fly Now '' from Rocky Jones , Tom Tom Jones Performer ``
Come to Me '' from The Pink Panther Strikes Again Vivante , Tony Tony Vivante Performer `` Ave Satani '' from The Omen Streisand ,
</item 14>

<item 15>
Robbie Coltrane
) Peter Barkworth ( 1975 ) John Hurt ( 1976 ) Derek Jacobi ( 1977 ) Peter Barkworth ( 1978 ) Edward Fox ( 1979 ) Alec Guinness ( 1980 ) Denholm Elliott ( 1981 )
Anthony Andrews ( 1982 ) Alec Guinness ( 1983 ) Alan Bates ( 1984 ) Tim Pigott - Smith ( 1985 ) Bob Peck ( 1986 ) Michael Gambon ( 1987 ) David Jason ( 1988 )
Ray McAnally ( 1989 ) John Thaw ( 1990 ) Ian Richardson ( 1991 ) Robert Lindsay ( 1992 ) John Thaw ( 1993 ) Robbie Coltrane ( 1994 ) Robbie Coltrane ( 1995 )
Robbie Coltrane ( 1996 ) Nigel Hawthorne ( 1997 ) Simon Russell Beale ( 1998 ) Tom Courtenay ( 1999 ) Michael Gambon ( 2000 ) Michael Gambon ( 2001 ) Michael
Gambon ( 2002 ) Albert Finney ( 2003 ) Bill Nighy ( 2004 ) Rhys Ifans ( 2005 )
</item 15>

<item 16>
Robbie Coltrane
Sgt . Troy 1985 Defence of the Realm Leo McAskey 1986 Caravaggio Scipione 1986 Mona Lisa Thomas Eat the Rich Jeremy 1988 Fruit Machine , The The Fruit Machine
Annabelle 1989 Henry V Falstaff 1989 Bert Rigby , You 're a Fool Sid Trample 1989 Let It Ride Ticket Seller 1989 Danny , the Champion of the World Victor Hazell
1989 Slipstream Montclaire 1990 Midnight Breaks Fat 1990 Nuns on the Run Charlie McManus / Sister Inviolata 1990 Perfectly Normal Alonzo Turner 1991 Pope Must
Die , The The Pope Must Die The Pope 1991 Triple Bogey on a Par Five Hole Steffano Baccardi Oh , What a Night Todd Nominated -- Genie Award for Best Performance
by an Actor in a Supporting Role 1993 Boswell & Johnson 's Tour of the Western Isles Dr. Samuel Johnson 1993 Adventures of Huck Finn , The The Adventures of
Huck Finn Duke 1995 GoldenEye Valentin Dmitrovich Zukovsky 1997 Buddy Dr.
</item 16>

<item 17>
Geoffrey Palmer (actor)
Two sitcom roles brought him attention in the 1970s : the hapless brother - in - law of Reggie Perrin in The Fall and Rise of Reginald Perrin ( 1976 -- 79 ) ,
and the phlegmatic Ben Parkinson in Carla Lane 's Butterflies ( 1978 -- 83 ) . He has continued to appear in productions written by Perrin creator David Nobbs ,
the latest being the radio comedy The Maltby Collection . He starred opposite Judi Dench for over a decade in the BBC situation comedy As Time Goes By ( 1992 --
2005 ) . During this time he also appeared with Dench in other productions , including the James Bond film Tomorrow Never Dies , in which he portrayed Admiral
Roebuck , and Mrs. Brown , playing Sir Henry Ponsonby to Dench 's Queen Victoria . He played Doctor Price in the Fawlty Towers episode `` The Kipper and the
Corpse '' , determined to get breakfast amidst the confusion caused by the death of a guest and Basil 's inept way of handling the emergency .
</item 17>

<item 18>
Geoffrey Palmer (1927–2020), an OBE-winning English actor, was known for *The Fall and Rise of Reginald Perrin*, *Butterflies* and *As Time Goes By*. *Summer of
’42* follows teenager Hermie’s sexual awakening and brief, tender relationship with grieving war bride Dorothy. The *Downton Abbey* summaries trace the Crawleys
and staff through 1920–25: romances, deaths, scandals, Green’s murder
</item 18>

<item 19>
Robbie Coltrane
Jaggers 2014 Effie Doctor Television ( edit ) Year Title Role Notes 1979 Play for Today Jimmie `` Waterloo Sunset '' 1980 The Lost Tribe Border Post Guard ``
Keep Us Alive '' 1981 Metal Mickey Jason `` Mickey the Demon Barber '' 1981 -- 1984 A Kick Up the Eighties All ten episodes 1981 Keep It in the Family Mr.
</item 19>

<item 20>
Geoffrey Palmer (actor)
as Field Marshal Douglas Haig Inspector Morse : `` The Infernal Serpent '' ( 1990 ) as Matthew Copley - Barnes Bergerac ( 1990 ) `` Roots of Evil '' as Nigel
Carter As Time Goes By ( 1992 -- 2005 ) as Lionel Hardcastle The Legacy of Reginald Perrin ( 1996 ) as Jimmy Anderson Alice Through the Looking Glass ( 1998 )
as White King The Savages ( 2001 ) as Donald The 1940s House ( 2001 ) as Narrator Absolute Power ( 2003 ) as Lord Harcourt Grumpy Old Men ( 2003 -- 2004 , 2006
) as Narrator He Knew He Was Right ( 2004 ) as Sir Marmaduke Rowley Grumpy Old Holidays ( 2006 ) as Narrator Ashes to Ashes : `` Episode 8 '' ( 2008 ) ; as Lord
Scarman The Long Walk to Finchley ( 2008 ) ;
</item 20>
=== END ITEM id=4adda1b96ec27900 ===

=== ITEM id=a945b3fd4a9bfb43 ===
Gold sentences and facts:
Sentence 0: The Walking Dead Cover of The Walking Dead No. 1 . Art by Tony Moore . Publication information Publisher Image Comics Schedule Monthly Format Ongoing series Genre Post-apocalyptic Publication date October 2003 -- present No. of issues 178 Creative team Created by Robert Kirkman Tony Moore Written by Robert Kirkman Artist ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Penciller ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Inker ( s ) Tony Moore ( # 1 -- 6 ) Charlie Adlard ( # 7 -- present ) Stefano Gaudiano ( # 115 -- present ) Letterer ( s ) Robert Kirkman ( # 1 -- 19 ) Rus Wooton ( # 20 -- present ) Colorist ( s ) Tony Moore ( # 1 -- 5 ) Cliff Rathburn ( # 6 -- present ) Editor ( s ) Aubrey Sitterson ( # 55 -- 70 ) Sina Grace ( # 67 -- 96 ) Sean Mackiewicz ( # 97 -- present )
  Fact 0.0: The Walking Dead No. 1 has a cover with art by Tony Moore.
  Fact 0.1: The Walking Dead is published by Image Comics.
  Fact 0.2: The Walking Dead has a monthly publication schedule.
  Fact 0.3: The Walking Dead is an ongoing series.
  Fact 0.4: The Walking Dead is a post-apocalyptic comic.
  Fact 0.5: The Walking Dead was published from October 2003 to the present.
  Fact 0.6: The Walking Dead has 178 issues.
  Fact 0.7: The Walking Dead was created by Robert Kirkman and Tony Moore.
  Fact 0.8: Robert Kirkman wrote The Walking Dead.
  Fact 0.9: Tony Moore was the artist for issues 1 to 6 of The Walking Dead.
  Fact 0.10: Charlie Adlard was the artist from issue 7 of The Walking Dead to the present.
  Fact 0.11: Tony Moore was the penciller for issues 1 to 6 of The Walking Dead.
  Fact 0.12: Charlie Adlard was the penciller from issue 7 of The Walking Dead to the present.
  Fact 0.13: Tony Moore was the inker for issues 1 to 6 of The Walking Dead.
  Fact 0.14: Charlie Adlard was the inker from issue 7 of The Walking Dead to the present.
  Fact 0.15: Stefano Gaudiano was an inker of The Walking Dead from issue 115 to the present.
  Fact 0.16: Robert Kirkman was the letterer of The Walking Dead for issues 1 to 19.
  Fact 0.17: Rus Wooton was the letterer of The Walking Dead from issue 20 to the present.
  Fact 0.18: Tony Moore was the colorist of The Walking Dead for issues 1 to 5.
  Fact 0.19: Cliff Rathburn was the colorist of The Walking Dead from issue 6 to the present.
  Fact 0.20: Aubrey Sitterson was an editor of The Walking Dead for issues 55 to 70.
  Fact 0.21: Sina Grace was an editor of The Walking Dead for issues 67 to 96.
  Fact 0.22: Sean Mackiewicz was an editor of The Walking Dead from issue 97 to the present.
Sentence 1: The Walking Dead debuted in 2003 , published by Image Comics , with art by Tony Moore for the first six issues and Cliff Rathburn shading the art after issue five . Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the first four trade paperbacks . The remainder were done by Adlard .
  Fact 1.0: The Walking Dead debuted in 2003.
  Fact 1.1: The Walking Dead was published by Image Comics.
  Fact 1.2: Tony Moore did the art for the first six issues of The Walking Dead.
  Fact 1.3: Cliff Rathburn shaded the art of The Walking Dead after issue five.
  Fact 1.4: Charlie Adlard took over as artist of The Walking Dead on issue 7.
  Fact 1.5: Robert Kirkman approached Charlie Adlard before Adlard took over as artist on issue 7.
  Fact 1.6: Tony Moore did the cover art for the first twenty-four issues of The Walking Dead.
  Fact 1.7: Tony Moore did the cover art for the first four trade paperbacks of The Walking Dead.
  Fact 1.8: Charlie Adlard did the remainder of the cover art of The Walking Dead.

Retrieved items:
<item 1>
The Walking Dead (comic book)
2008 The Walking Dead # 37 -- 48 Lori and Judith The Walking Dead : Book Five 978 - 1607061717 May 5 , 2010 The Walking Dead # 49 -- 60 Abraham The Walking Dead
: Book Six 978 - 1607063278 October 26 , 2010 The Walking Dead # 61 -- 72 Carl The Walking Dead : Book Seven 978 - 1607064398 October 18 , 2011 The Walking Dead
# 73 -- 84 Rick The Walking Dead : Book Eight 978 - 1607065937 September 26 , 2012 The Walking Dead # 85 -- 96 Andrea The Walking Dead : Book Nine 978 -
1607067986 September 17 , 2013 The Walking Dead # 97 -- 108 Negan The Walking Dead : Book Ten 978 - 1632150349 September 3 , 2014 The Walking Dead # 109 -- 120
Ezekiel The Walking Dead : Book Eleven 978 - 1632152718 February 25 ,
</item 1>

<item 2>
The Walking Dead (comic book)
Contents ( hide ) 1 Publication history 2 Story arcs 3 Specials 4 List of characters 4.1 The undead / reanimated 5 Reception 6 Other media 6.1 Television
adaptations 6.2 Animation comic 6.3 The Walking Dead : The Game 6.4 The Walking Dead : All Out War 6.5 Novels 7 Collected editions 7.1 Trade paperbacks 7.2
Hardcovers 7.3 Omnibus editions 7.4 Compendium editions 7.5 Other publications 8 References 8.1 Comic books 9 External links Publication history ( edit ) The
original pitch by Kirkman and Moore was for a followup to George A. Romero 's Night of the Living Dead , with the series taking place in the 1960s . Image
Comics co-founder Jim Valentino suggested using an original concept instead so the creators would own the property outright . The revised pitch became The
Walking Dead . The Walking Dead debuted in 2003 , published by Image Comics , with art by Tony Moore for the first six issues and Cliff Rathburn shading the art
after issue five .
</item 2>

<item 3>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore
, Tony ( cover ) ( col ) , Kirkman , Robert ( let ) . The Walking Dead v2 : Miles Behind Us , 9 : 1 - 29 ( June 2004 ) , 1071 N. Batavia St. , Suite A , Orange
, CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore , Tony ( cover ) (
col ) , Kirkman , Robert ( let ) . The Walking Dead v2 : Miles Behind Us , 11 : 1 - 31 ( August 2004 ) , 1071 N. Batavia St.
</item 3>

<item 4>
The Walking Dead (comic book)
The Walking Dead v1 : Days Gone Bye , 1 : 1 - 26 ( October 8 , 2003 ) , 1071 N. Batavia St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w )
, Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead v1 : Days Gone Bye , 2 : 1 - 26 ( November 12 , 2003 ) , 1071 N. Batavia
St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Moore , Tony ( p ) , Moore , Tony ( i ) , Kirkman , Robert ( let ) . The Walking Dead
v1 : Days Gone Bye , 3 : 1 - 24 ( December 10 , 2003 ) , 1071 N. Batavia St.
</item 4>

<item 5>
The Walking Dead (comic book)
2005 Collects # 1 -- 24 The Walking Dead : Volume 2 Deluxe HC 1 - 60706 - 029 - 9 February 17 , 2009 Collects # 25 -- 48 The Walking Dead : Volume 3 Deluxe HC 1
- 60706 - 330 - 1 February 2 , 2011 Collects # 49 -- 72 The Walking Dead : Volume 4 Deluxe HC 1 - 60706 - 616 - 5 December 12 , 2012 Collects # 73 -- 96 The
Walking Dead : Volume 5 Deluxe HC 1 - 63215 - 042 - 5 November 19 , 2014 Collects # 97 -- 120 The Walking Dead : Volume 6 Deluxe HC 1 - 63215 - 521 - 4 December
2 , 2015 Collects # 121 -- 144 The Walking Dead : Volume 7 Deluxe HC 1 - 53430 - 335 - 9 November 7 , 2017 Collects # 145 -- 168 Compendium editions ( edit )
Softcover compendium editions collect 48 comic issues each .
</item 5>

<item 6>
The Walking Dead (comic book)
12 : Life Among Them 1 - 60706 - 254 - 2 August 3 , 2010 The Walking Dead # 67 -- 72 November 2009 -- May 2010 The Walking Dead Vol. 13 : Too Far Gone 1 - 60706
- 329 - 8 November 23 , 2010 The Walking Dead # 73 -- 78 June 2010 -- October 2010 7 The Walking Dead Vol. 14 : No Way Out 1 - 60706 - 392 - 1 June 22 , 2011
The Walking Dead # 79 -- 84 November 2010 -- April 2011 The Walking Dead Vol. 15 : We Find Ourselves 1 - 60706 - 440 - 5 December 27 , 2011 The Walking Dead #
85 -- 90 May 2011 -- October 2011 8 The Walking Dead Vol. 16 : A Larger World 1 - 60706 - 559 - 2 June 6 , 2012 The Walking Dead # 91 -- 96 November 2011 --
April 2012 The Walking Dead Vol.
</item 6>

<item 7>
The Walking Dead (comic book)
`` Comic Legends : Was Walking Dead Going to be Night of the Living Dead ? '' . Comic Book Resources . Retrieved 2017 - 10 - 23 . Jump up ^ `` Image Comics
Announces ' The Walking Dead Weekly ' and New Omnibus '' . Comic Book Resources . October 26 , 2010 . Retrieved December 15 , 2011 . Jump up ^ Wigler , Josh .
`` ' Walking Dead ' Death Was Necessary , Producer Says '' . MTV News . Though Shane is killed by young Carl in the comics , ... Jump up ^ The Walking Dead No.
54 Jump up ^ `` Scott Pilgrim Kicks Off 2010 Eisner Awards '' Archived 2010 - 11 - 14 at WebCite , San Diego Comic - Con , accessed April 1 , 2011 . Jump up ^
Sunde , Eric . `` Walking Dead Omnibus Review : It 's a slice of fried gold . '' , IGN , January 10 , 2006 Jump up ^ Callan , Jonathan ( September 28 , 2008 ) .
`` Baltimore : Image Comics Panel '' .
</item 7>

<item 8>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones , cover colors ,
back cover ) ( i ) , Adlard , Charlie ( cover ) ( col ) , Wooton , Rus ( let ) . The Walking Dead v5 : The Best Defense , 29 : 1 - 28 ( June 2006 ) , 1071 N.
Batavia St. , Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ,
cover colors , back cover ) ( i ) , Adlard , Charlie ( cover ) ( col ) , Wooton , Rus ( let ) . The Walking Dead v6 : This Sorrowful Life , 33 : 1 - 29 (
December 2006 ) , 1071 N. Batavia St.
</item 8>

<item 9>
Fear the Walking Dead (season 1)
1 Talking Dead Fear the Walking Dead Episodes season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video
games Season One `` 400 Days '' Two Michonne Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise
of the Governor The Road to Woodbury The Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series
Television series Aaron Alden Amy Jessie Anderson Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel
Abraham Ford Gareth The Governor Gregory Beth Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly
Milton Mamet Caesar Martinez Deanna Monroe Paul `` Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol Peletier Sophia Peletier
Eugene Porter Glenn Rhee Lizzie and Mika Samuels Simon Gabriel Stokes Bob Stookey T - Dog Shane Walsh Sasha Williams Tyreese Williams Retrieved from ``
https://en.wikipedia.org/w/index.
</item 9>

<item 10>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Moore , Tony ( p ) , Moore , Tony , Rathburn , Cliff ( gray tones ) ( i ) , Kirkman ,
Robert ( let ) . The Walking Dead v1 : Days Gone Bye , 6 : 1 - 23 ( March 2004 ) , 1071 N. Batavia St. , Suite A , Orange , CA 92867 : Image Comics Kirkman ,
Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore , Tony ( cover ) ( col ) , Kirkman , Robert ( let ) .
The Walking Dead v2 : Miles Behind Us , 7 : 1 - 29 ( April 2004 ) , 1071 N. Batavia St.
</item 10>

<item 11>
The Walking Dead (comic book)
So who won ? '' . Blastr . Retrieved February 12 , 2015 . Jump up ^ Miller , Liz Shannon ( March 15 , 2015 ) . `` ' The Walking Dead ' Creator Robert Kirkman :
Hold On To Your Rights ! '' . Indiewire . Retrieved March 24 , 2015 . Jump up ^ Sullivan , Michael Patrick . WEEK OF THE DEAD I : Robert Kirkman , Comic Book
Resources , May 19 , 2008 ^ Jump up to : Sullivan , Michael Patrick . WEEK OF THE DEAD II : Charlie Adlard , Comic Book Resources , May 20 , 2008 Jump up ^ ``
Tony Moore 's The Walking Dead Cover Art Gallery '' . Retrieved October 24 , 2014 . Jump up ^ chulwinik - 62949 . `` Fear the Walking Dead ( TV Series 2015 -- )
'' . IMDb . ^ Jump up to : Cronin , Brian ( 2017 - 10 - 22 ) . `` Comic Legends : Was Walking Dead Going to be Night of the Living Dead ? '' .
</item 11>

<item 12>
The Walking Dead (comic book)
A new group arrives in Alexandria , and meet the imprisoned Negan . Volume 23 : Whispers Into Screams ( Issues 133 -- 138 ) A new threat emerges as living
people disguised as walkers attack , calling themselves The Whisperers . Tensions arise within Hilltop after Carl loses his temper . Some residents question
both him and their leader . Meanwhile , Paul has captured a member of the Whisperers and discovers the full implications of this new threat to Hilltop . Volume
24 : Life And Death ( Issues 139 -- 144 ) Carl continues to learn more about The Whisperers and a survivor 's fate is decided while another steps down .
Blunders are made and a deadly promise given that is all too real . Lines are crossed that will affect everyone . Volume 25 : No Turning Back ( Issues 145 --
150 ) Rick reveals the survivors who died at the hands of Alpha and the Whisperers . Residents of the communities demand retaliation and some question Rick 's
leadership . Rick declares war on the Whisperers and must use a former enemy as a last resort .
</item 12>

<item 13>
The Walking Dead (comic book)
It focuses on Rick Grimes , a Kentucky deputy who is shot in the line of duty and awakens from a coma in a zombie apocalypse that has resulted in a state - wide
quarantine . After joining with other survivors , including his loved ones , he gradually takes on the role of leader of a community as it struggles to survive
the zombie apocalypse . First issued in 2003 by publisher Image Comics , the comic is written by Kirkman with art by Moore ( issues No. 1 -- 6 ) and Charlie
Adlard ( issue No. 7 onward ) . Moore continued to do the covers through issue No. 24 . The Walking Dead received the 2007 and 2010 Eisner Award for Best
Continuing Series at San Diego Comic - Con International . The series was adapted into the AMC television series The Walking Dead , which premiered in 2010 .
The television program loosely follows the storyline of the comic book .
</item 13>

<item 14>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore
, Tony ( cover ) ( col ) , Kirkman , Robert ( let ) . The Walking Dead v4 : The Heart 's Desire , 19 : 1 - 32 ( June 2005 ) , 1071 N. Batavia St. , Suite A ,
Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones , cover colors , back cover
) ( i ) , Adlard , Charlie ( cover ) ( col ) , Wooton , Rus ( let ) . The Walking Dead v5 : The Best Defense , 27 : 1 - 30 ( April 2006 ) , 1071 N. Batavia St.
</item 14>

<item 15>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics External links ( edit ) Official website ( hide ) The Walking Dead Robert Kirkman Tony Moore Charlie Adlard Comic
books The Walking Dead Television series The Walking Dead Episodes season 1 5 6 7 8 Accolades Soundtrack Vol. 1 Talking Dead Fear the Walking Dead Episodes
season 1 Web series The Walking Dead Torn Apart Cold Storage Fear the Walking Dead Flight 462 Miscellaneous Video games Season One `` 400 Days '' Two Michonne
Three : A New Frontier Other games Survival Instinct Road to Survival Rides The Walking Dead : The Ride Novels Rise of the Governor The Road to Woodbury The
Fall of the Governor Descent Invasion Search and Destroy Return to Woodbury Characters Lists Comic book series Television series Aaron Alden Amy Jessie Anderson
Andrea Axel Tara Chambler Clementine Daryl Dixon Merle Dixon Dwight Rosita Espinosa Lee Everett King Ezekiel Abraham Ford Gareth The Governor Gregory Beth
Greene Hershel Greene Maggie Greene Carl Grimes Lori Grimes Rick Grimes Dale Horvath Jadis Morgan Jones Lilly Milton Mamet Caesar Martinez Deanna Monroe Paul ``
Jesus '' Monroe Spencer Monroe Morales Michonne Negan Olivia The Prisoners Carol
</item 15>

<item 16>
The Walking Dead (comic book)
2017 Jay Bonansinga Collected editions ( edit ) The series has so far been assembled into the following collections : Trade paperbacks ( edit ) The trade
paperbacks collect story arcs of six issues each , but contain only the story and none of the original cover art from the comics . Each paperback follows the
convention of having a three - word title . The zombies in the cover art for each paperback form part of a larger image if placed end to end . Each story arc is
re-released in hardcover books containing two , omnibus editions containing four , and compendiums containing eight story arcs . Title ISBN Release Date
Collected Material Issues Published Hardcover Book Number Omnibus Number Compendium Number The Walking Dead Vol. 1 : Days Gone Bye 1 - 58240 - 358 - 9 May 12 ,
2004 The Walking Dead # 1 -- 6 October 2003 -- March 2004 The Walking Dead Vol.
</item 16>

<item 17>
The Walking Dead (comic book)
, Suite A , Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore
, Tony ( cover ) ( col ) , Kirkman , Robert ( let ) . The Walking Dead v2 : Miles Behind Us , 12 : 1 - 29 ( September 2004 ) , 1071 N. Batavia St. , Suite A ,
Orange , CA 92867 : Image Comics Kirkman , Robert ( w ) , Adlard , Charlie ( p ) , Adlard , Charlie , Rathburn , Cliff ( gray tones ) ( i ) , Moore , Tony (
cover ) ( col ) , Kirkman , Robert ( let ) . The Walking Dead v3 : Safety Behind Bars , 16 : 1 - 33 ( February 2005 ) , 1071 N. Batavia St.
</item 17>

<item 18>
The Walking Dead (comic book)
Animation comic ( edit ) AMC released an animated film of the first part of Issue No. 1 of the comic with animation by Juice Films , voice acting by Phil LaMarr
and art by Tony Moore . The Walking Dead : the game ( edit ) Main article : The Walking Dead ( video game ) On February 18 , 2011 , Telltale Games announced
plans to create an episodic video game based on the series , which was scheduled to debut in fall 2011 and was released worldwide in April 2012 . The Walking
Dead : The Game consists of five episodes , released between April and November 2012 . Additional downloadable content , 400 Days , was released in July 2013 .
Kirkman has said that , unlike typical zombie games such as Left 4 Dead , `` it ( focuses ) more on characterization and emotion than action '' . The first
episode of the sequel , The Walking Dead : Season Two , was released in December 2013 with episode 2 being released in March 2014 , episode 3 in May 2014 ,
episode 4 in July 2014 , and episode 5 in August 2014 .
</item 18>

<item 19>
The Walking Dead (comic book)
Wetpaint.com. 2014 - 10 - 08 . Retrieved 2015 - 09 - 01 . Jump up ^ Slezak , Michael ( July 10 , 2015 ) . `` Fear the Walking Dead Trailer Is Finally Here ! (
And So 's the Premiere Date ! ) '' . TVLine . Retrieved July 10 , 2015 . Jump up ^ Ausiello , Michael ( March 9 , 2015 ) . `` AMC 's Walking Dead Spinoff Snags
Two - Season Order , Premiere Date '' . TVLine . Retrieved March 9 , 2015 . Jump up ^ `` More Walking Dead Goodness : Robert Kirkman Tours the Set , Motion
Comic , and a Contest ! '' . Dread Central . Jump up ^ Schram , Kevin . `` The Walking Dead Video Game Coming From Telltale Games ( Adventure Game Makers
Announce Zombie Adventure Game , Have Big Day Today In All ) '' Archived March 18 , 2012 , at the Wayback Machine.
</item 19>

<item 20>
The Walking Dead (comic book)
Charlie Adlard took over as artist on issue # 7 , after he was approached by Kirkman . Moore also did the cover art for the first twenty - four issues and the
first four trade paperbacks . The remainder were done by Adlard . When the television series premiered in October 2010 , Image Comics announced The Walking Dead
Weekly . The first 52 issues of the series began to be reprinted on January 5 , 2011 , with one issue per week for a year . The series is periodically
re-published in trade paperbacks which contain six issues each , hardcover books with twelve issues and occasional bonus material , omnibus editions of twenty -
four issues , and compendium editions of forty - eight issues . Story arcs ( edit ) Volume 1 : Days Gone Bye ( Issues 1 -- 6 ) Rick Grimes , a sheriff 's deputy
from Kentucky , is wounded in the line of duty and emerges from a coma to find the world overrun by the undead . He returns home to find his house ransacked and
his wife and son gone .
</item 20>
=== END ITEM id=a945b3fd4a9bfb43 ===

=== ITEM id=0e2d394071143854 ===
Gold sentences and facts:
Sentence 0: The Battle of Stones River or Second Battle of Murfreesboro, was fought from December 31, 1862, to January 2, 1863, in Middle Tennessee, as the culmination of the Stones River Campaign in the Western Theater of the American Civil War.
  Fact 0.0: The Battle of Stones River is also called the Second Battle of Murfreesboro.
  Fact 0.1: The Battle of Stones River was fought from December 31, 1862, to January 2, 1863.
  Fact 0.2: The Battle of Stones River was fought in Middle Tennessee.
  Fact 0.3: The Battle of Stones River was the culmination of the Stones River Campaign.
  Fact 0.4: The Stones River Campaign took place in the Western Theater of the American Civil War.
Sentence 1: The Battle of the Ch'ongch'on River, also known as the Battle of the Ch'ongch'on () or the Second Phase Campaign Western Sector (), was a decisive battle in the Korean War, and it took place from November 25 to December 2, 1950, along the Ch'ongch'on River Valley in the northwestern part of North Korea.
  Fact 1.0: The Battle of the Ch'ongch'on River is also known as the Battle of the Ch'ongch'on.
  Fact 1.1: The Battle of the Ch'ongch'on River is also known as the Second Phase Campaign Western Sector.
  Fact 1.2: The Battle of the Ch'ongch'on River was a decisive battle in the Korean War.
  Fact 1.3: The Battle of the Ch'ongch'on River took place from November 25 to December 2, 1950.
  Fact 1.4: The Battle of the Ch'ongch'on River took place along the Ch'ongch'on River Valley.
  Fact 1.5: The Ch'ongch'on River Valley is in the northwestern part of North Korea.

Retrieved items:
<item 1>
Korean War
The Korean War (in South Korean Hangul: 한국전쟁 ; Hanja: 韓國戰爭 ; RR: "Hanguk Jeonjaeng " , "Korean War"; in North Korean Chosŏn'gŭl: 조국해방전쟁 ; Hancha: 祖國解放戰爭 ; MR:
"Choguk haebang chǒnjaeng " , "Fatherland Liberation War"; 25 June 1950 – 27 July 1953) was a war between North Korea (with the support of China and the Soviet
Union) and South Korea (with the principal support of the United States).

 The war began on 25 June 1950 when North Korea invaded South Korea.

 The United Nations, with the United States as the principal force, came to the aid of South Korea.

 China came to the aid of North Korea, and the Soviet Union also gave some assistance to the North.
</item 1>

<item 2>
Battle of Piqua
The Battle of Piqua, also known as the Battle of Pekowee or Pekowi, was part of the western campaign during the American Revolutionary War.

 Led by General George Rogers Clark, over 1,000 soldiers (among them Daniel Boone and Simon Kenton) crossed the Ohio River near present-day Cincinnati and
burned five Shawnee villages, including Old Chillicothe, along the Little Miami River.

 Peter Loramie's Store, a British trading post-located in what was later Fort Loramie, Ohio in Shelby County, Ohio-, was also burned by Clark's men.

 The Shawnee gradually withdrew during the first few days before finally engaging American forces 7 miles west of Springfield, Ohio on August 8, 1780.

 Joseph Rogers, a cousin of George Rogers Clark, had previously accompanied him to Kentucky and was later captured by the Shawnee near Maysville.

 Despite having been adopted by the tribe, he was killed during the battle while trying to join American forces.
</item 2>

<item 3>
Second Battle of Fort Wagner
The Second Battle of Fort Wagner, also known as the Second Assault on Morris Island or the Battle of Fort Wagner, Morris Island, was fought on July 18, 1863,
during the American Civil War.

 Union Army troops commanded by Brig. Gen. Quincy Gillmore, launched an unsuccessful assault on the Confederate fortress of Fort Wagner, which protected Morris
Island, south of Charleston Harbor.

 The battle came one week after the First Battle of Fort Wagner.
</item 3>

<item 4>
Battle of Blue Licks
The Battle of Blue Licks, fought on August 19, 1782, was one of the last battles of the American Revolutionary War.

 The battle occurred ten months after Lord Cornwallis's famous surrender at Yorktown, which had effectively ended the war in the east.

 On a hill next to the Licking River in what is now Robertson County, Kentucky (but was then in Kentucky County, Virginia), a force of about 50 American and
Canadian Loyalists along with 300 American Indians ambushed and routed 182 Kentucky militiamen.

 It was the last victory for the Loyalists and Natives during the frontier war.
</item 4>

<item 5>
Battle of Gaines's Mill
The Battle of Gaines's Mill, sometimes known as the First Battle of Cold Harbor or the Battle of Chickahominy River, took place on June 27, 1862, in Hanover
County, Virginia, as the third of the Seven Days Battles (Peninsula Campaign) of the American Civil War.

 Following the inconclusive Battle of Beaver Dam Creek (Mechanicsville) the previous day, Confederate General Robert E. Lee renewed his attacks against the
right flank of the Union Army, relatively isolated on the northern side of the Chickahominy River.

 There, Brig. Gen. Fitz John Porter's V Corps had established a strong defensive line behind Boatswain's Swamp.

 Lee's force was destined to launch the largest Confederate attack of the war, about 57,000 men in six divisions.

 Porter's reinforced V Corps held fast for the afternoon as the Confederates attacked in a disjointed manner, first with the division of Maj. Gen. A.P. Hill,
then Maj. Gen. Richard S. Ewell, suffering heavy casualties.

 The arrival of Maj. Gen. Stonewall Jackson's command was delayed, preventing the full concentration of Confederate force before Porter received some
reinforcements from the VI Corps.
</item 5>

<item 6>
Chonsa
Chŏnsa is the first level military rank of North Korea.

 It is a combined title held by soldiers, airman, and seaman equivalent to an E-1 on most western military rank scales.
</item 6>

<item 7>
Battle of Malvern Hill
The Battle of Malvern Hill, also known as the Battle of Poindexter's Farm, was fought on July 1, 1862 between the Confederate Army of Northern Virginia, led by
Gen. Robert E. Lee, and the Union Army of the Potomac under Maj. Gen. George B. McClellan.

 It was the final battle of the Seven Days Battles during the American Civil War, taking place on a 130 ft elevation of land known as Malvern Hill, near the
Confederate capital of Richmond, Virginia and just one mile (1.6 km) from the James River.

 Including inactive reserves, more than fifty thousand soldiers from each side took part, using more than two hundred pieces of artillery and three warships.
</item 7>

<item 8>
Northern Virginia Campaign
The Northern Virginia Campaign, also known as the Second Bull Run Campaign or Second Manassas Campaign, was a series of battles fought in Virginia during August
and September 1862 in the Eastern Theater of the American Civil War.

 Confederate General Robert E. Lee followed up his successes of the Seven Days Battles in the Peninsula Campaign by moving north toward Washington, D.C., and
defeating Maj. Gen. John Pope and his Army of Virginia.
</item 8>

<item 9>
The text covers Civil War battles, campaigns, and orders of battle. In June 1862, Stonewall Jackson’s victories at Cross Keys and Port Republic enabled him to
join Robert E. Lee near Richmond. Lee’s Seven Days Battles (June 25–July 1) drove McClellan’s Union army from Richmond; Gaines’s Mill and Malvern Hill are
highlighted. Later events include Lee’s Northern Virginia and Maryland campaigns, Antietam (22,717 casualties), Stones River
</item 9>

<item 10>
Battle of the Ch'ongch'on River
The Battle of the Ch'ongch'on River, also known as the Battle of the Ch'ongch'on () or the Second Phase Campaign Western Sector (), was a decisive battle in the
Korean War, and it took place from November 25 to December 2, 1950, along the Ch'ongch'on River Valley in the northwestern part of North Korea.

 In response to the successful Chinese First Phase Campaign against the United Nations forces, General Douglas MacArthur launched the Home-by-Christmas
Offensive to evict the Chinese forces from Korea and to end the war.

 Anticipating this reaction, the Chinese People's Volunteer Army Commander Peng Dehuai planned a counteroffensive, dubbed the "Second Phase Campaign", against
the advancing UN forces.
</item 10>

<item 11>
Battle of Prek Klok II
The Battle of Prek Klok II occurred on March 10, 1967, during Operation Junction City when American military forces were conducting a search and destroy
operation against the Viet Cong forces in Tay Ninh Province west of the capital of South Vietnam, Saigon.

 During the course of the operation they had already had a significant engagement in the Battle of Prek Klok I.

 During the night, Artillery Fire Support Patrol Base II at Prek Klok was attacked by two communist battalions, resulting in a short battle.

 This was the second major battle of Operation Junction City.

 The communists started by mortaring the base and launching anti-tank fire at the armored personnel carriers (APCs) surrounding the base.

 Attacks came from the north and east, followed by an infantry charge out of wooded areas from the southwest.

 With the help of air strikes from nearby planes, as well as artillery and ample supplies flown in by helicopter, the Americans easily repelled the communist
attack, which consisted of two battalions.

 The Americans killed 197 communists but lost only three of their men.
</item 11>

<item 12>
2nd Arkansas Mounted Rifles
The 2nd Arkansas Mounted Rifles (1861–1865) was a Confederate Army infantry regiment that served during the American Civil War.

 Raised in 1861, the regiment consisted of nine companies, which were drawn from various counties in Arkansas.

 Throughout the course of the war, the 2nd Arkansas Mounted Rifles fought in a number of battles, including those at Wilson's Creek and Pea Ridge, and
participated in a number of campaigns such as Tullahoma, Atlanta and the Carolinas.

 The regiment's final battle came at Bentonville in March 1865 after which its remaining personnel were consolidated into the 1st Arkansas Consolidated Mounted
Rifles.
</item 12>

<item 13>
Battle of Port Republic
The Battle of Port Republic was fought on June 9, 1862, in Rockingham County, Virginia, as part of Confederate Army Maj. Gen. Thomas J. "Stonewall" Jackson's
campaign through the Shenandoah Valley during the American Civil War.

 Port Republic was a fierce contest between two equally determined foes and was the most costly battle fought by Jackson's Army of the Valley during its
campaign.

 Together, the battles of Cross Keys (fought the previous day) and Port Republic were the decisive victories in Jackson's Valley Campaign, forcing the Union
armies to retreat and leaving Jackson free to reinforce Gen. Robert E. Lee for the Seven Days Battles outside Richmond, Virginia.
</item 13>

<item 14>
Battle of Cross Keys
The Battle of Cross Keys was fought on June 8, 1862, in Rockingham County, Virginia, as part of Confederate Army Maj. Gen. Thomas J. "Stonewall" Jackson's
campaign through the Shenandoah Valley during the American Civil War.

 Together, the battles of Cross Keys and Port Republic the following day were the decisive victories in Jackson's Valley Campaign, forcing the Union armies to
retreat and leaving Jackson free to reinforce Gen. Robert E. Lee for the Seven Days Battles outside Richmond, Virginia.
</item 14>

<item 15>
Battle of Stones River
The Battle of Stones River or Second Battle of Murfreesboro, was fought from December 31, 1862, to January 2, 1863, in Middle Tennessee, as the culmination of
the Stones River Campaign in the Western Theater of the American Civil War.

 Of the major battles of the Civil War, Stones River had the highest percentage of casualties on both sides.

 Although the battle itself was inconclusive, the Union Army's repulse of two Confederate attacks and the subsequent Confederate withdrawal were a much-needed
boost to Union morale after the defeat at the Battle of Fredericksburg, and it dashed Confederate aspirations for control of Middle Tennessee.
</item 15>

<item 16>
Battle of Berestechko
The Battle of Berestechko (Polish: "Bitwa pod Beresteczkiem" ; Ukrainian: Берестецька битва, Битва під Берестечком ) was fought between the Ukrainian Cossacks,
led by Hetman Bohdan Khmelnytsky, aided by their Crimean Tatar allies, and a Polish army under King John II Casimir.

 It was a battle of a Cossack rebellion in Ukraine that took place in the years 1648–1657 after the expiration of a two-year truce.

 Fought from 28 to 30 June 1651, the battle took place in the province of Volhynia, on the hilly plain south of the Styr River.

 The Polish camp was on the river opposite Berestechko and faced south, towards the Cossack army about two kilometers away, whose right flank was against the
River Pliashivka (Pliashova) and the Tatar army on their left flank.

 It was probably the largest European land battle of the 17th century.
</item 16>

<item 17>
Roscoe Channing
Roscoe H. Channing, Jr. (January 7, 1868 – April 1, 1961) was an All-American football player, member of the Rough Riders and mining executive.

 Channing was an All-American halfback for Princeton University.

 He was one of eleven players selected by Caspar Whitney for the first ever College Football All-America Team in 1889.

 When the Spanish–American War commenced in 1898, Channing enlisted in Theodore Roosevelt's Rough Riders.

 Roosevelt took pride in how many Ivy League football players enlisted in the Rough Riders.

 Channing later went into the mining business and managed the mining operations of the Whitney family.

 In the 1920s, he formed a partnership with his friend Cornelius Vanderbilt Whitney.

 The two formed the Hudson Bay Mining and Smelting Company in Flin Flon, Saskatchewan, Canada, and Channing served as the company's President.

 Channing died in 1961.
</item 17>

<item 18>
John Bowman: Kentucky’s first county lieutenant, sheriff, and county-court justice; Revolutionary War officer under George Rogers Clark. Joseph Follett: Civil
War soldier awarded the Medal of Honor for actions at Island Number Ten and Stones River. Benjamin Lincoln: Continental major general involved in the Saratoga,
Charleston, and Yorktown surrenders. Benedict Arnold defected to Britain after plotting to surrender West Point; John André was hanged for aiding him. Andrew
Bryan founded Savannah’s first Black Baptist churches.
</item 18>

<item 19>
King Kang of Chu
King Kang of Chu (, died 545 BC) was from 559 to 545 BC the king of Chu, a major power during the Spring and Autumn period of ancient China.

 Born Xiong Zhao (), he succeeded his father King Gong of Chu.

 His reign was marked by constant wars with Jin, Chu's traditional enemy, and Wu, its new enemy.

 He ruled for 15 years and was succeeded by his son, Jia'ao, who would four years later be murdered by King Kang's younger brother King Ling of Chu.
</item 19>

<item 20>
The entries span Revolutionary War figures, battles, and units; a Scottish clan battle; a 17th-century Ukrainian-Polish battle; and a Civil War regiment.
Benjamin Logan led Kentucky militia and statehood efforts; his brother John served in Virginia politics and became Kentucky’s first treasurer. Frontier
conflicts included the 1780 Westervelt massacre, 1782 Blue Licks defeat, and Clark’s 1780 Piqua campaign. Other topics include Yorktown, Germantown, the
</item 20>
=== END ITEM id=0e2d394071143854 ===

=== ITEM id=530efc7071b92189 ===
Gold sentences and facts:
Sentence 0: The ability to compare ammunition is a direct result of the invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted . As manufacturing and automation replaced hand tools , the ability to compare bullets became impossible due to the standardization of molds within a specific company . However , experts in the field postulated that there were microscopic differences on each barrel left during the manufacturing process . These differences were a result of wear on the machines and since each new weapon caused a tiny amount of wear , each barrel would be slightly different from every other barrel produced by that company . Also , each bullet fired from a specific barrel would be printed with the same marks , allowing investigators to identify the weapon that fired a specific bullet .
  Fact 0.0: The ability to compare ammunition is a direct result of the invention of rifling.
  Fact 0.1: Rifling was invented around the turn of the 16th century.
  Fact 0.2: Rifling forces the bullet to spin as it travels down the barrel of the weapon.
  Fact 0.3: Rifling greatly increases the bullet's accuracy.
  Fact 0.4: At the same time, rifling leaves marks on the bullet that are indicative of that particular barrel.
  Fact 0.5: Before mass production of firearms, each barrel and bullet mold was hand made by gunsmiths, making each one unique.
  Fact 0.6: The first successful documented case of forensic firearm examination occurred in 1835.
  Fact 0.7: In that 1835 case, a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect's home.
  Fact 0.8: In that 1835 case, the match confirmed that the suspect made the bullet.
  Fact 0.9: Further evidence that the bullet maker was the perpetrator was found in his home.
  Fact 0.10: The bullet maker was convicted.
  Fact 0.11: As manufacturing and automation replaced hand tools, the ability to compare bullets became impossible.
  Fact 0.12: The ability to compare bullets became impossible due to the standardization of molds within a specific company.
  Fact 0.13: Experts in the field postulated that there were microscopic differences on each barrel left during the manufacturing process.
  Fact 0.14: These differences resulted from wear on the machines.
  Fact 0.15: Since each new weapon caused a tiny amount of wear, each barrel would be slightly different from every other barrel produced by that company.
  Fact 0.16: Each bullet fired from a specific barrel would be printed with the same marks.
  Fact 0.17: The same marks allow investigators to identify the weapon that fired a specific bullet.

Retrieved items:
<item 1>
Stone Age
Starting in the grasslands of the rift , Homo erectus , the predecessor of modern humans , found an ecological niche as a tool - maker and developed a
dependence on it , becoming a `` tool equipped savanna dweller . '' Stone Age in archaeology Beginning of the Stone Age Obsidian projectile point The oldest
indirect evidence found of stone tool use is fossilised animal bones with tool marks ; these are 3.4 million years old and were found in the Lower Awash Valley
in Ethiopia . Archaeological discoveries in Kenya in 2015 , identifying possibly the oldest known evidence of hominin use of tools to date , have indicated that
Kenyanthropus platyops ( a 3.2 to 3.5 - million - year - old Pliocene hominin fossil discovered in Lake Turkana , Kenya in 1999 ) may have been the earliest
tool - users known . The oldest stone tools were excavated from the site of Lomekwi 3 in West Turkana , northwestern Kenya , and date to 3.3 million years old .
</item 1>

<item 2>
Stone Age
There is additional evidence that Oldowan , or Mode 1 , tools were utilized in `` percussion technology '' ; that is , they were designed to be gripped at the
blunt end and strike something with the edge , from which use they were given the name of choppers . Modern science has been able to detect mammalian blood
cells on Mode 1 tools at Sterkfontein , Member 5 East , in South Africa . As the blood must have come from a fresh kill , the tool users are likely to have done
the killing and used the tools for butchering . Plant residues bonded to the silicon of some tools confirm the use to chop plants . Although the exact species
authoring the tools remains unknown , Mode 1 tools in Africa were manufactured and used predominantly by Homo habilis . They can not be said to have developed
these tools or to have contributed the tradition to technology . They continued a tradition of yet unknown origin . As chimpanzees sometimes naturally use
percussion to extract or prepare food in the wild , and may use either unmodified stones or stones that they have split , creating an Oldowan tool , the
tradition may well be far older than its current record .
</item 2>

<item 3>
Stone Age
Mode 2 is often found in association with H. erectus . It makes sense that the most advanced tools should have been innovated by the most advanced Hominan ;
consequently , they are typically given credit for the innovation . A Mode 2 tool is a biface consisting of two concave surfaces intersecting to form a cutting
edge all the way around , except in the case of tools intended to feature a point . More work and planning go into the manufacture of a Mode 2 tool . The
manufacturer hits a slab off a larger rock to use as a blank . Then large flakes are struck off the blank and worked into bifaces by hard - hammer percussion on
an anvil stone . Finally the edge is retouched : small flakes are hit off with a bone or wood soft hammer to sharpen or resharpen it . The core can be either
the blank or another flake . Blanks are ported for manufacturing supply in places where nature has provided no suitable stone . Although most Mode 2 tools are
easily distinguished from Mode 1 , there is a close similarity of some Oldowan and some Acheulean , which can lead to confusion .
</item 3>

<item 4>
Stone Age
106 Jump up ^ Barham & Mitchell 2008 , p. 147 Jump up ^ BBC News , 21 / 05 / 2015 : Oldest stone tools pre-date earliest humans ^ Jump up to : Harmand , Sonia ;
et al. ( 21 May 2015 ) . `` 3.3 - million - year - old stone tools from Lomekwi 3 , West Turkana , Kenya '' . Nature . 521 : 310 -- 315 . PMID 25993961 . doi :
10.1038 / nature14464 . Jump up ^ Rogers & Semaw 2009 , pp. 162 -- 163 Jump up ^ Rogers & Semaw 2009 , p. 155 Jump up ^ As to whether aethiopicus is the genus
Australopithecus or the genus Paranthropus , broken out to include the more robust forms , anthropological opinion is divided and both usages occur in the
professional sources . Jump up ^ Rogers & Semaw 2009 , p. 164 Jump up ^ `` Neolithic Vinca was a metallurgical culture '' . Archaeo News . Reuters.
</item 4>

<item 5>
Stone Age
Prior to the discovery of these `` Lomekwian '' tools , the oldest known stone tools had been found at several sites at Gona , Ethiopia , on the sediments of
the paleo - Awash River , which serve to date them . All the tools come from the Busidama Formation , which lies above a disconformity , or missing layer ,
which would have been from 2.9 to 2.7 mya . The oldest sites containing tools are dated to 2.6 -- 2.55 mya . One of the most striking circumstances about these
sites is that they are from the Late Pliocene , where previous to their discovery tools were thought to have evolved only in the Pleistocene . Excavators at the
locality point out that : `` ... the earliest stone tool makers were skilled flintknappers ... The possible reasons behind this seeming abrupt transition from
the absence of stone tools to the presence thereof include ... gaps in the geological record . '' The species who made the Pliocene tools remains unknown .
</item 5>

<item 6>
Stone Age
It is dated 1.53 -- 1.27 mya . The date of the tools therefore probably does not exceed 1.5 mya ; 1.4 is often given as a date . This chronology , which is
definitely later than in Kenya , supports the `` out of Africa '' hypothesis for Acheulean , if not for the Hominans . A Biface ( trihedral ) from Amar Merdeg
at Zagros foothill , Ilam , National Museum of Iran From Southwest Asia , as the Levant is now called , the Acheulean extended itself more slowly eastward ,
arriving at Isampur , India , about 1.2 mya . It does not appear in China and Korea until after 1mya and not at all in Indonesia . There is a discernible
boundary marking the furthest extent of the Acheulean eastward before 1 mya , called the Movius Line , after its proposer , Hallam L. Movius . On the east side
of the line the small flake tradition continues , but the tools are additionally worked Mode 1 , with flaking down the sides .
</item 6>

<item 7>
Stone Age
Similarly there is no evidence that the Mediterranean was passable at Gibraltar or anywhere else to H. erectus or earlier hominans . They might have reached
Italy and Spain along the coasts . In northern Europe pebble tools are found earliest at Happisburgh , United Kingdom , from 0.8 mya . The last traces are from
Kent 's Cavern , dated 0.5 mya . By that time H. erectus is regarded as having been extinct ; however , a more modern version apparently had evolved , Homo
heidelbergensis , who must have inherited the tools . He also explains the last of the Acheulean in Germany at 0.4 mya . In the late 19th and early 20th
centuries archaeologists worked on the assumptions that a succession of Hominans and cultures prevailed , that one replaced another .
</item 7>

<item 8>
Stone Age
This is a Mode 1 , or Oldowan , stone tool from the western Sahara . Oldowan in Africa Main article : Oldowan The earliest documented stone tools have been
found in eastern Africa , manufacturers unknown , at the 3.3 million year old site of Lomekwi 3 in Kenya . Better known are the later tools belonging to an
industry known as Oldowan , after the type site of Olduvai Gorge in Tanzania . The tools were formed by knocking pieces off a river pebble , or stones like it ,
with a hammerstone to obtain large and small pieces with one or more sharp edges . The original stone is called a core ; the resultant pieces , flakes .
Typically , but not necessarily , small pieces are detached from a larger piece , in which case the larger piece may be called the core and the smaller pieces
the flakes . The prevalent usage , however , is to call all the results flakes , which can be confusing . A split in half is called bipolar flaking .
Consequently , the method is often called `` core - and - flake '' .
</item 8>

<item 9>
Stone Age
About 700,000 years ago , a new Lower Paleolithic tool , the hand ax , appeared . The earliest European hand axes are assigned to the Abbevillian industry ,
which developed in northern France in the valley of the Somme River ; a later , more refined hand - ax tradition is seen in the Acheulian industry , evidence of
which has been found in Europe , Africa , the Middle East , and Asia . Some of the earliest known hand axes were found at Olduvai Gorge ( Tanzania ) in
association with remains of H. erectus . Alongside the hand - axe tradition there developed a distinct and very different stone - tool industry , based on
flakes of stone : special tools were made from worked ( carefully shaped ) flakes of flint . In Europe , the Clactonian industry is one example of a flake
tradition . The early flake industries probably contributed to the development of the Middle Paleolithic flake tools of the Mousterian industry , which is
associated with the remains of Neanderthal man . This is a Mode 1 , or Oldowan , stone tool from the western Sahara .
</item 9>

<item 10>
Stone Age
Some Oldowan tools are more carefully prepared to form a more regular edge . One distinguishing criterion is the size of the flakes . In contrast to the Oldowan
`` small flake '' tradition , Acheulean is `` large flake : '' `` The primary technological distinction remaining between Oldowan and the Acheulean is the
preference for large flakes ( > 10 cm ) as blanks for making large cutting tools ( handaxes and cleavers ) in the Acheulean . '' `` Large Cutting Tool ( LCT )
'' has become part of the standard terminology as well . In North Africa , the presence of Mode 2 remains a mystery , as the oldest finds are from Thomas Quarry
in Morocco at 0.9 mya . Archaeological attention , however , shifts to the Jordan Rift Valley , an extension of the East African Rift Valley ( the east bank of
the Jordan is slowly sliding northward as East Africa is thrust away from Africa ) . Evidence of use of the Nile Valley is in deficit , but Hominans could
easily have reached the palaeo - Jordan river from Ethiopia along the shores of the Red Sea , one side or the other .
</item 10>
=== END ITEM id=530efc7071b92189 ===
