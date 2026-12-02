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

=== ITEM id=b300ac7f5f9fc390 ===
Gold sentences and facts:
Sentence 0: A '' Time for Choosing Speech '' Play media In support of Goldwater , Reagan delivers the address , A Time for Choosing . The speech launches Reagan to national prominence . Date October 27 , 1964 ( 1964 - 10 - 27 ) Duration 29 : 33 Location Los Angeles County , California , U.S. Also known as `` The Speech '' Type Televised campaign speech Participants Ronald Reagan Website Video clip , audio , transcript
  Fact 0.0: The speech 'A Time for Choosing' is also known as 'The Speech'.
  Fact 0.1: The speech 'A Time for Choosing' is a televised campaign speech.
  Fact 0.2: Ronald Reagan delivers the address 'A Time for Choosing' in support of Barry Goldwater.
  Fact 0.3: The speech launches Reagan to national prominence.
  Fact 0.4: The speech is dated October 27, 1964.
  Fact 0.5: The speech runs 29 minutes and 33 seconds.
  Fact 0.6: The speech was held in Los Angeles County, California, U.S.
  Fact 0.7: The participant in the speech is Ronald Reagan.
  Fact 0.8: A video clip, audio, and a transcript of the speech are available on a website.
Sentence 1: Many versions of the speech exist , since it was altered over many weeks . Contrary to popular belief , however , the speech was not given at the 1964 Republican National Convention in San Francisco , California as a nomination speech for presidential candidate Senator Barry Goldwater ; Richard Nixon gave that nomination speech . Reagan , though he campaigned for Goldwater , did not use `` A Time for Choosing '' until October 27 , 1964 , when it was part of a pre-recorded television program , Rendezvous with Destiny . In his autobiography , An American Life , Reagan recalled going to bed that night `` hoping I had n't let Barry down . ''
  Fact 1.0: Many versions of the speech exist.
  Fact 1.1: The speech was altered over many weeks.
  Fact 1.2: Contrary to popular belief, the speech was not given at the 1964 Republican National Convention in San Francisco, California, as a nomination speech for presidential candidate Barry Goldwater.
  Fact 1.3: Richard Nixon gave the nomination speech for Goldwater at the 1964 Republican National Convention.
  Fact 1.4: Reagan campaigned for Goldwater.
  Fact 1.5: Reagan did not use 'A Time for Choosing' until October 27, 1964.
  Fact 1.6: On October 27, 1964, the speech was part of a pre-recorded television program called Rendezvous with Destiny.
  Fact 1.7: In his autobiography, An American Life, Reagan recalled going to bed that night hoping he had not let Barry down.

Retrieved items:
<item 1>
Gerald Ford
Reagan launched his campaign in autumn of 1975 and won numerous primaries , including North Carolina , Texas , Indiana , and California , but failed to get a
majority of delegates ; Reagan withdrew from the race at the Republican Convention in Kansas City , Missouri . The conservative insurgency did lead to Ford
dropping the more liberal Vice President Nelson Rockefeller in favor of U.S. Senator Bob Dole of Kansas . In addition to the pardon dispute and lingering
anti-Republican sentiment , Ford had to counter a plethora of negative media imagery . Chevy Chase often did pratfalls on Saturday Night Live , imitating Ford ,
who had been seen stumbling on two occasions during his term . As Chase commented , `` He even mentioned in his own autobiography it had an effect over a period
of time that affected the election to some degree . '' Ford 's 1976 election campaign benefitted from his being an incumbent president during several
anniversary events held during the period leading up to the United States Bicentennial . The Washington , D.C. fireworks display on the Fourth of July was
presided over by the President and televised nationally .
</item 1>

<item 2>
A Time for Choosing
State of the Union : 1982 1984 1985 1986 Books Where 's the Rest of Me ? ( 1965 autobiography ) ( with Richard G. Hubler ) An American Life ( 1990 autobiography
) ( with Robert Lindsey ) The Reagan Diaries ( 2007 ) ( edited by Douglas Brinkley ) Elections California gubernatorial election , 1966 1970 Republican Party
presidential primaries , 1968 1976 1980 1984 Republican National Convention 1968 1976 1980 1984 Ronald Reagan presidential campaign , 1980 `` There you go again
'' `` Make America Great Again '' United States presidential election , 1976 1980 1984 `` Morning in America '' `` Bear in the woods '' Popular culture In
fiction In music U.S. Postage stamps The Day Reagan Was Shot ( 2001 film ) The Reagans ( 2003 film ) Reagan ( 2011 documentary ) The Butler ( 2013 film )
Killing Reagan ( 2016 film ) `` What would Reagan do ? ''
</item 2>

<item 3>
A Time for Choosing
Family Jack Reagan ( father ) Nelle Wilson Reagan ( mother ) Neil Reagan ( brother ) Jane Wyman ( first wife ) Nancy Reagan ( second wife ) Maureen Reagan (
daughter ) Michael Reagan ( adopted son ) Patti Davis ( daughter ) Ron Reagan ( son ) Rex ( dog ) ← Jimmy Carter George H.W. Bush → Book Retrieved from ``
https://en.wikipedia.org/w/index.php?title=A_Time_for_Choosing&oldid=805876525 '' Categories : Speeches by Ronald Reagan 1964 speeches United States
presidential election , 1964 Hidden categories : All articles with unsourced statements Articles with unsourced statements from March 2016 Articles containing
video clips Talk Contents About Wikipedia Deutsch עברית Português Scots Simple English Edit links This page was last edited on 18 October 2017 , at 05 : 38 .
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
President of the United States
The New York Times . Retrieved November 8 , 2009 . There is the small , minority - owned firm with deep ties to President Obama 's Chicago backers , made
eligible by the Federal Reserve to handle potentially lucrative credit deals . ' I want to know how these firms are picked and who picked them , ' Mr. Wilson ,
the group 's president , tells his eager researchers . Jump up ^ See : Peabody , Bruce G. ; Gant , Scott E. ( 1999 ) . `` The Twice and Future President :
Constitutional Interstices and the Twenty - Second Amendment '' . Minnesota Law Review . Minneapolis , MN : Minnesota Law Review . 83 ( 565 ) . ; alternatively
, see : Albert , Richard ( 2005 ) . `` The Evolving Vice Presidency '' . Temple Law Review . Philadelphia , PA : Temple University of the Commonwealth System of
Higher Education . 78 ( 811 , at 856 -- 9 ) . Jump up ^ See GPO Annotated U.S. Constitution , 2002 Ed .
</item 4>

<item 5>
A Time for Choosing
A shining city on a hill : Ronald Reagan 's economic rhetoric , 1951 -- 1989 ( Greenwood , 1991 ) Perlstein , Rick ( 2009 ) . Before the Storm : Barry Goldwater
and the Unmaking of the American Consensus . Nation Books . pp. 509ff . Ritter , Kurt W. `` Ronald Reagan and ' the speech ' : The rhetoric of public relations
politics . '' Western Journal of Communication ( 1968 ) 32 # 1 pp. 50 -- 58 External links ( edit ) Wikisource has original text related to this article : A
Time for Choosing Ronald Reagan , `` A time for choosing '' ( 1964 ) Online Transcript , audio , and video of the broadcast Analysis of `` The Speech '' ,
</item 5>

<item 6>
Gerald Ford
: Zable 1988 : Not presented 1989 : Ebert 1990 : Reagan 1991 : Gibson 1992 : Kemp 1993 : Alexander 1994 : Johnson 1995 : Mathias 1996 : Wooden 1997 : Payne 1998
: Dole 1999 : Richardson 2000 : Staubach 2001 : Cohen 2002 : Shriver 2003 : de Varona 2004 : Page 2005 : Ride 2006 : Kraft 2007 : Tagliabue 2008 : Glenn 2009 :
Albright 2010 : Mitchell 2011 : Dunwoody 2012 : Allen 2013 : Dungy 2014 : Mills 2015 : Jackson 2016 : Ueberroth 2017 : Brooke - Marciniak National Football
Foundation Gold Medal winners 1958 : Dwight D. Eisenhower 1959 : Douglas MacArthur 1960 : Herbert Hoover & Amos Alonzo Stagg 1961 : John F. Kennedy 1962 : Byron
`` Whizzer '' White 1963 : Roger Q. Blough 1964 : Donold B.
</item 6>

<item 7>
United States Bill of Rights
Speech rights were expanded significantly in a series of 20th - and 21st - century court decisions that protected various forms of political speech , anonymous
speech , campaign financing , pornography , and school speech ; these rulings also defined a series of exceptions to First Amendment protections . The Supreme
Court overturned English common law precedent to increase the burden of proof for libel suits , most notably in New York Times Co. v. Sullivan ( 1964 ) .
Commercial speech is less protected by the First Amendment than political speech , and is therefore subject to greater regulation . The Free Press Clause
protects publication of information and opinions , and applies to a wide variety of media . In Near v. Minnesota ( 1931 ) and New York Times v. United States (
1971 ) , the Supreme Court ruled that the First Amendment protected against prior restraint -- pre-publication censorship -- in almost all cases . The Petition
Clause protects the right to petition all branches and agencies of government for action . In addition to the right of assembly guaranteed by this clause , the
Court has also ruled that the amendment implicitly protects freedom of association .
</item 7>

<item 8>
Meet the Press
Massachusetts 2004 Democratic National Convention August 29 , 2004 New York City , New York 2004 Republican National Convention October 31 , 2004 New York City
, New York Two days before the U.S. presidential election October 8 , 2007 Des Moines , Iowa Interview with John Edwards November 11 , 2007 Des Moines , Iowa
Interview with Barack Obama December 30 , 2007 Des Moines , Iowa Interview with Mike Huckabee , two days before the 2008 Iowa caucuses January 6 , 2008 Bedford
, New Hampshire Two days before the New Hampshire primaries January 13 , 2008 South Carolina Interview with Hillary Clinton during her 2008 presidential
campaign January 20 , 2008 New York City , New York Roundtable discussion January 27 , 2008 Tampa , Florida June 29 , 2008 Jackson Hole , Wyoming Western
Governors ' Association annual meeting and Simi Valley , California ( Reagan Library ) July 27 , 2008 London , England Barack Obama 's overseas trip August 10 ,
2008 Beijing , China 2008 Beijing Olympics August 24 , 2008 Denver , Colorado 2008 Democratic National Convention August 31 ,
</item 8>

<item 9>
Gerald Ford
UPI.com . Retrieved November 4 , 2011 . Jump up ^ Ford , Gerald ( September 8 , 1974 ) . `` Gerald R. Ford Pardoning Richard Nixon '' . Great Speeches
Collection . The History Place . Retrieved December 30 , 2006 . ^ Jump up to : Shane , Scott ( December 29 , 2006 ) . `` For Ford , Pardon Decision Was Always
Clear - Cut '' . The New York Times . p . A1 . Retrieved September 8 , 2009 . Jump up ^ `` Ford Testimony on Nixon Pardon -- C - SPAN Video Library '' .
C-spanvideo.org . October 17 , 1974 . Retrieved December 30 , 2012 . Jump up ^ `` Sitting presidents and vice presidents who have testified before congressional
committees '' ( PDF ) . Senate.gov. 2004 . Retrieved November 22 , 2015 . Jump up ^ `` Fred Barnes on Conversations with Bill Kristol '' .
</item 9>

<item 10>
A Time for Choosing
audio , and video of the broadcast Analysis of `` The Speech '' , The History Channel ( hide ) Ronald Reagan 40th President of the United States ( 1981 -- 1989
) 33rd Governor of California ( 1967 -- 1975 ) Life and politics Birthplace Pitney Store Boyhood home Rancho del Cielo Filmography Presidential Library Death
and state funeral Political positions Governship of California Namesakes and memorials Presidency First inauguration Second inauguration Domestic policy
Economic policy Economic Recovery Tax Act of 1981 Tax Reform Act of 1986 Assassination attempt Strategic Defense Initiative Foreign policy Reagan Doctrine Cold
War 1st term 2nd term 1985 Geneva Summit 1986 Reykjavík Summit INF Treaty 1987 Washington Summit 1988 Moscow Summit Invasion of Grenada Iran -- Contra affair
International trips The Grace Commission Cabinet Federal judicial appointments Supreme Court controversies Administration scandals `` We begin bombing in five
minutes '' Speeches Ronald Reagan Speaks Out Against Socialized Medicine `` A Time for Choosing '' Reagan 's Neshoba County Fair `` states ' rights '' speech
First inaugural address Second inaugural address `` Ash heap of history '' `` Evil empire '' `` Tear down this wall ! ''
</item 10>

<item 11>
A Time for Choosing
A Time for Choosing - wikipedia A Time for Choosing Jump to : navigation , search A '' Time for Choosing Speech '' Play media In support of Goldwater , Reagan
delivers the address , A Time for Choosing . The speech launches Reagan to national prominence . Date October 27 , 1964 ( 1964 - 10 - 27 ) Duration 29 : 33
Location Los Angeles County , California , U.S. Also known as `` The Speech '' Type Televised campaign speech Participants Ronald Reagan Website Video clip ,
audio , transcript This article is part of a series about Ronald Reagan Electoral history Political positions Early life Career Films Public image Governor of
California Governorship 1976 General election Primaries Convention 40th President of the United States Presidency Timeline Policies Domestic Reaganomics Foreign
Reagan Doctrine International trips Appointments Cabinet Judicial appointments First Term Campaign for the Presidency 1980 general election Primaries Convention
1st inauguration Assassination attempt Invasion of Grenada Cold War Second Term Re-election campaign 1984 general election Primaries Convention 2nd inauguration
Cold War Libya bombing Challenger disaster Iran -- Contra affair `` Tear down this wall ! ''
</item 11>

<item 12>
A Time for Choosing
Santa Barbara , California : ABC - CLIO , 2009 . p. 384 Jump up ^ Cannon , Lou ( June 6 , 2004 ) . `` Actor , Governor , President , Icon '' . The Washington
Post . p . A01 . Retrieved January 26 , 2008 . Jump up ^ Cannon ( 2001 ) , p. 36 Jump up ^ Peter Schweizer ; Wynton C. Hall ( 2007 ) . Landmark Speeches of the
American Conservative Movement . Texas A&M University Press . p. 42 . Retrieved April 26 , 2012 . Further reading ( edit ) Bimes , Terri . `` Ronald Reagan and
the New Conservative Populism . '' ( Institute of Governmental Studies , 2002 ) . online Friedenberg , Robert V. ( 2002 ) . Notable Speeches in Contemporary
Presidential Campaigns . Greenwood . pp. 143ff . Kiewe , Amos , Davis W. Houck , and Davis L. Houck .
</item 12>

<item 13>
A Time for Choosing
In his autobiography , An American Life , Reagan recalled going to bed that night `` hoping I had n't let Barry down . '' Speaking for Goldwater , Reagan
stressed his belief in the importance of smaller government . In the speech , he revealed his ideological motivation : `` The Founding Fathers knew a government
ca n't control the economy without controlling people . And they knew when a government sets out to do that , it must use force and coercion to achieve its
purpose . So we have come to a time for choosing . '' He also said , `` You and I are told we must choose between a left or right , but I suggest there is no
such thing as a left or right . There is only an up or down . Up to man 's age - old dream -- the maximum of individual freedom consistent with law and order --
or down to the ant heap of totalitarianism . '' The speech raised $1 million for Goldwater 's campaign , and is considered the event that launched Reagan 's
political career . Aftermath ( edit ) To this day , `` The Speech '' is considered one of the most effective ever made on behalf of a candidate .
</item 13>

<item 14>
Gerald Ford
fireworks display on the Fourth of July was presided over by the President and televised nationally . On July 7 , 1976 , the President and First Lady served as
hosts at a White House state dinner for Queen Elizabeth II and Prince Philip of the United Kingdom , which was televised on the Public Broadcasting Service
network . The 200th anniversary of the Battles of Lexington and Concord in Massachusetts gave Ford the opportunity to deliver a speech to 110,000 in Concord
acknowledging the need for a strong national defense tempered with a plea for `` reconciliation , not recrimination '' and `` reconstruction , not rancor ''
between the United States and those who would pose `` threats to peace '' . Speaking in New Hampshire on the previous day , Ford condemned the growing trend
toward big government bureaucracy and argued for a return to `` basic American virtues '' . Ford ( at right ) and Jimmy Carter in a debate on September 23 ,
1976 . Democratic nominee and former Georgia governor Jimmy Carter campaigned as an outsider and reformer , gaining support from voters dismayed by the
Watergate scandal and Nixon pardon . After the Democratic National Convention , he held a huge 33 - point lead over Ford in the polls .
</item 14>

<item 15>
A Time for Choosing
Nevertheless , Barry Goldwater lost the election by one of the largest margins in history . Soon afterwards , Reagan was asked to run for Governor of California
; he ran for office and won election in 1966 . Reagan was later dubbed the `` Great Communicator '' in recognition of his effective oratory skills . References
( edit ) Jump up ^ Reagan , Ronald ( 1990 ) . An American Life : The Autobiography . New York City : Simon & Schuster . p. 143 . ISBN 0671691988 . Retrieved 31
March 2014 . When it was over , the others in the room said I had done well . But I was still nervous about it and , when I went to bed , I was hoping I had n't
let Barry down ^ Jump up to : `` A Time for Choosing '' . PBS . Retrieved April 17 , 2007 . Jump up ^ Richard A. Harris , Daniel J. Tichenor . A History of the
U.S. Political System : Ideas , Interests , and Institutions , Volume 1 . Santa Barbara , California : ABC - CLIO , 2009 .
</item 15>

<item 16>
49th Academy Awards
Hank Hank Simms Announcer of the 49th annual Academy Awards Mirisch , Walter Walter Mirisch ( AMPAS President ) Gave opening remarks welcoming guests to the
awards ceremony Chase , Chevy Chevy Chase Explains the voting rules to the public O'Neal , Tatum Tatum O'Neal Presenter of the award for Best Supporting Actor
Feldman , Marty Marty Feldman Presenter of the Short Films Awards Scheider , Roy Roy Scheider Presenter of the Special Achievement Award Keller , Marthe Marthe
Keller Presenter of the award for Best Art Direction Ali , Muhammad Muhammad Ali Sylvester Stallone Presenters of the award for Best Supporting Actress Holden ,
William William Holden Presenter of the award for Best Film Editing Skelton , Red Red Skelton Presenter of the award for Best Sound Tyson , Cicely Cicely Tyson
Presenter of the Irving G. Thalberg Memorial Award to Pandro S. Berman Sutherland , Donald Donald Sutherland Presenter of the award for Best Cinematography
Bailey , Pearl Pearl Bailey Presenter of the award for Best Foreign Language Film Ann - Margret Presenter of the Music Awards Hellman , Lillian Lillian Hellman
Presenter of the Documentary Awards Diamond ,
</item 16>

<item 17>
Gerald Ford
Time . Retrieved September 16 , 2009 . Jump up ^ Ford , Gerald ( May 23 , 2001 ) . `` Address by President Gerald R. Ford , May 23 , 2001 '' . United States
Senate . Retrieved December 30 , 2006 . Jump up ^ Jackson , Harold ( December 27 , 2006 ) . `` Guardian newspaper obituary '' . The Guardian . London .
Retrieved December 30 , 2006 . Jump up ^ Reeves , Richard ( 1975 ) . A Ford , not a Lincoln . Jump up ^ James Midgley ; Michelle Livermore ( 2008 ) . The
Handbook of Social Policy . SAGE . p. 162 . ISBN 1 - 4129 - 5076 - 7 . Jump up ^ Hoff , Joan ( 1995 ) . Nixon Reconsidered . Basic Books . p. 69 . ISBN 0 - 465
- 05105 - 7 . Jump up ^ `` Gerald R. Ford 's Remarks Upon Taking the Oath of Office as President '' .
</item 17>

<item 18>
Reinforcement
Jump up ^ Toby L. Martin , C.T. Yu , Garry L. Martin & Daniela Fazzio ( 2006 ) : On Choice , Preference , and Preference For Choice . The Behavior Analyst Today
, 7 ( 2 ) , 234 -- 48 BAO Jump up ^ Schacter , Daniel L. , Daniel T. Gilbert , and Daniel M. Wegner . `` Chapter 7 : Learning . '' Psychology . ; Second Edition
. N.p. : Worth , Incorporated , 2011 . 284 - 85 . ^ Jump up to : Bettinghaus , Erwin P. , Persuasive Communication , Holt , Rinehart and Winston , Inc. , 1968
Jump up ^ Skinner , B.F. , The Behavior of Organisms . An Experimental Analysis , New York : Appleton - Century - Crofts. 1938 Jump up ^ `` MATHEMATICAL
PRINCIPLES OF REINFORCEMENT : '' . cogprints.org . Retrieved 29 January 2017 . Jump up ^ Epstein , L.H. 1982 . Skinner for the Classroom .
</item 18>

<item 19>
Gerald Ford
Jump up ^ Shabecoff , Philip . `` 160,000 Mark Two 1775 Battles ; Concord Protesters Jeer Ford -- Reconciliation Plea '' , The New York Times , April 20 , 1975
, p. 1 . Jump up ^ Shabecoff , Philip . `` Ford , on Bicentennial Trip , Bids U.S. Heed Old Values '' , The New York Times , April 19 , 1975 , p. 1 . Jump up ^
`` 1976 Presidential Debates '' . CNN . Retrieved September 28 , 2011 . Jump up ^ Lehrer , Jim ( 2000 ) . `` 1976 : No Audio and No Soviet Domination '' .
Debating Our Destiny . PBS . Retrieved March 31 , 2007 . Jump up ^ `` Presidential Election 1976 States Carried '' . multied.com . Retrieved December 31 , 2006
. Jump up ^ `` Jimmy Carter '' . U.S. Inaugural Addresses . Bartleby.com . January 20 , 1977 .
</item 19>

<item 20>
A Time for Choosing
INF Treaty Post-Presidency Presidential Library Medal of Freedom Bibliography An American Life The Reagan Diaries Alzheimer 's diagnosis State funeral Legacy
Speeches and debates `` A Time for Choosing '' Reagan Era Reagan Award `` A Time for Choosing '' , also known as `` The Speech '' , was a speech presented
during the 1964 U.S. presidential election campaign by future president Ronald Reagan on behalf of Republican candidate Barry Goldwater . The speech launched
Reagan into national prominence . Contents ( hide ) 1 Background 2 Aftermath 3 References 4 Further reading 5 External links Background ( edit ) Many versions
of the speech exist , since it was altered over many weeks . Contrary to popular belief , however , the speech was not given at the 1964 Republican National
Convention in San Francisco , California as a nomination speech for presidential candidate Senator Barry Goldwater ; Richard Nixon gave that nomination speech .
Reagan , though he campaigned for Goldwater , did not use `` A Time for Choosing '' until October 27 , 1964 , when it was part of a pre-recorded television
program , Rendezvous with Destiny .
</item 20>
=== END ITEM id=b300ac7f5f9fc390 ===

=== ITEM id=44f72795f074629d ===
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
Some anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle . However , anthropologist Beverly Strassmann has
proposed that the energy savings of not having to continuously maintain the uterine lining more than offsets energy cost of having to rebuild the lining in the
next fertility cycle , even in species such as humans where much of the lining is lost through bleeding ( overt menstruation ) rather than reabsorbed ( covert
menstruation ) . Many have questioned the evolution of overt menstruation in humans and related species , speculating on what advantage there could be to losing
blood associated with dismantling the endometrium , rather than absorbing it , as most mammals do . Humans do , in fact , reabsorb about two - thirds of the
endometrium each cycle . Strassmann asserts that overt menstruation occurs not because it is beneficial in itself . Rather , the fetal development of these
species requires a more developed endometrium , one which is too thick to reabsorb completely . Strassman correlates species that have overt menstruation to
those that have a large uterus relative to the adult female body size .
</item 1>

<item 2>
Menstruation
Scotland is the first country to ban period poverty . In 2015 a petition was put forward in England seeking the elimination of the 5 % `` tampon tax '' . The
government voted in favour but it has yet to be implemented due to Brexit complications . In England , one in ten women between 14 and 21 can not afford
menstrual management products . In the United States , nine states have eliminated the tampon tax , and seven states have introduced legislation . In January
2018 , California rejected a proposal to eliminate tampon tax . Evolution All female placental mammals have a uterine lining that builds up when the animal is
fertile , but it is dismantled when the animal is infertile . Most female mammals have an estrous cycle , yet only primates ( including humans ) , several
species of bats , and elephant shrews have a menstrual cycle . ( Killer whales , Orcinus orca , are one of the few species to experience menopause . ) Some
anthropologists have questioned the energy cost of rebuilding the endometrium every fertility cycle .
</item 2>

<item 3>
Menstruation
Menstrual cups are usually made of silicone and can last 5 years or longer . Reusable cloth pads -- Pads that are made of cotton ( often organic ) , terrycloth
, or flannel , and may be handsewn ( from material or reused old clothes and towels ) or storebought . Padded panties or period - proof underwear -- Reusable
cloth ( usually cotton ) underwear with extra absorbent layers sewn in to absorb flow . Some also use patented technology to be leak resistant , such as the
brand THINX . Sea sponges -- Natural sponges , worn internally like a tampon to absorb menstrual flow . Blanket , towel -- ( also known as a draw sheet ) --
large reusable piece of cloth , most often used at night , placed between legs to absorb menstrual flow . Non-commercial items In developing countries , many
poor women can not afford commercial feminine hygiene products . Instead , they use materials found in the environment or other improvised materials .
</item 3>

<item 4>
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
</item 4>

<item 5>
Menstruation
Menstruation - wikipedia Menstruation Jump to : navigation , search This article is about humans . For other mammals , see Menstruation ( mammal ) . Figure
showing the progression of the menstrual cycle and the different hormones contributing to it . Menstruation , also known as a period or monthly , is the regular
discharge of blood and mucosal tissue ( known as menses ) from the inner lining of the uterus through the vagina . The first period usually begins between
twelve and fifteen years of age , a point in time known as menarche . However , periods may occasionally start as young as eight years old and still be
considered normal . The average age of the first period is generally later in the developing world , and earlier in the developed world . The typical length of
time between the first day of one period and the first day of the next is 21 to 45 days in young women , and 21 to 31 days in adults ( an average of 28 days ) .
Bleeding usually lasts around 2 to 7 days . Menstruation stops occurring after menopause , which usually occurs between 45 and 55 years of age .
</item 5>

<item 6>
Menstruation
Menstrual products ( also called `` feminine hygiene '' products ) are made to absorb or catch menstrual blood . A number of different products are available -
some are disposable , some are reusable . Where women can afford it , items used to absorb or catch menses are usually commercially manufactured products .
Disposable products Disposable sanitary napkin Tampon in plastic applicator Sanitary napkins ( also called sanitary towels or pads ) -- Rectangular pieces of
material worn attached to the underwear to absorb menstrual flow , often with an adhesive backing to hold the pad in place . Disposable pads may contain wood
pulp or gel products , usually with a plastic lining and bleached . Tampons -- Disposable cylinders of treated rayon / cotton blends or all - cotton fleece ,
usually bleached , that are inserted into the vagina to absorb menstrual flow . Disposable menstrual cups made of soft plastic -- A firm , flexible cup - shaped
device worn inside the vagina to collect menstrual flow . Reusable products Menstrual cup Cloth menstrual pad Menstrual cups -- A firm , flexible bell - shaped
device worn inside the vagina to collect menstrual flow . Menstrual cups are usually made of silicone and can last 5 years or longer .
</item 6>

<item 7>
Menstruation
The egg is released from an ovary around day fourteen in the cycle ; the thickened lining of the uterus provides nutrients to an embryo after implantation . If
pregnancy does not occur , the lining is released in what is known as menstruation . Contents ( hide ) 1 Onset and frequency 2 Health effects 2.1 Cramps 2.2
Mood and behavior 2.3 Bleeding 2.4 Menstrual disorders 3 Ovulation suppression 3.1 Birth control 3.2 Breastfeeding 4 Menstrual management 4.1 Disposable
products 4.2 Reusable products 4.3 Non-commercial items 5 Society and culture 5.1 Traditions and taboos 5.1. 1 Islam 5.1. 2 Judaism 5.1. 3 Hinduism 5.1. 4
Christianity 5.1. 5 Secular culture 5.1.
</item 7>

<item 8>
Menstruation
Menstruation : A Cultural History . Palgrave Macmillan . ISBN 1 - 4039 - 3935 - 7 . Retrieved 9 November 2013 . Knight , Chris ( 1995 ) . Blood Relations :
Menstruation and the Origins of Culture . New Haven and London : Yale University . ISBN 0 - 300 - 04911 - 0 . Retrieved 9 November 2013 . External links
Wikiquote has quotations related to : Menstruation Wikimedia Commons has media related to Menstruation . Museum of Menstruation Human physiology of sexual
reproduction Menstrual cycle Menarche Menstruation Follicular phase Ovulation Luteal phase Gametogenesis Spermatogenesis ( spermatogonium spermatocyte spermatid
sperm ) Oogenesis ( oogonium oocyte ootid ovum ) Germ cell ( gonocyte gamete ) Human sexual behavior Sexual arousal Sexual intercourse Masturbation Erection
Orgasm Ejaculation Insemination Fertilisation / Fertility Implantation Pregnancy Postpartum period Mechanics of sex Life span Prenatal development / Sexual
dimorphism / Sexual differentiation ( Feminization Virilization
</item 8>

<item 9>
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
</item 9>

<item 10>
Menstruation
Instead , they use materials found in the environment or other improvised materials . Absorption materials that may be used by women who can not afford anything
else include : sand , ash , small hole in earth , cloth , whole leaf , leaf fibre ( such as water hyacinth , banana , papyrus , cotton fibre ) , paper ( toilet
paper , re-used newspaper , pulped and dried paper ) , animal pelt e.g. goat skin , double layer of underwear , skirt or sari . Society and culture Amra Padatik
India , celebration of Menstrual Hygiene Day in India Traditions and taboos Main article : Culture and menstruation Further information : Menstrual taboo Many
religions have menstruation - related traditions . Islam Islam prohibits sexual contact with women during menstruation in the 2nd chapter of the Quran . Women
are exempted from Salah ( prayer ) . They are also prohibited from fasting and obligatory fasts of Ramadan are to be performed during other days . During menses
pilgrimages are allowed ; however , circumambulation of the Kaaba is prohibited and is to be performed during other times .
</item 10>
=== END ITEM id=44f72795f074629d ===

=== ITEM id=e52186524fb6e142 ===
Gold sentences and facts:
Sentence 0: The Raiders had a great chance to score a touchdown early in the game after cornerback Charles Woodson intercepted Buccaneers quarterback Brad Johnson 's pass on the third play of the game and returned it 12 yards to the Tampa Bay 36 - yard line . However , six plays later , Tampa Bay defensive end Simeon Rice sacked Raiders quarterback Rich Gannon on third down , forcing Oakland to settle for kicker Sebastian Janikowski 's 40 - yard field goal to give them a 3 -- 0 lead .
  Fact 0.0: Cornerback Charles Woodson intercepted a pass thrown by Buccaneers quarterback Brad Johnson.
  Fact 0.1: The interception happened on the third play of the game.
  Fact 0.2: Charles Woodson returned the interception 12 yards to the Tampa Bay 36-yard line.
  Fact 0.3: The Raiders had a great chance to score a touchdown early in the game after the interception.
  Fact 0.4: Six plays after the interception, Tampa Bay defensive end Simeon Rice sacked Raiders quarterback Rich Gannon on third down.
  Fact 0.5: The sack forced Oakland to settle for a field goal.
  Fact 0.6: Kicker Sebastian Janikowski kicked a 40-yard field goal for Oakland.
  Fact 0.7: The field goal gave Oakland a 3-0 lead.
Sentence 1: Still , even Gruden had trouble getting the offense in sync during his first year as Tampa Bay 's head coach . In 2002 , the Buccaneers ranked 25th in the league in total yards gained ( 5,222 ) . Quarterback Brad Johnson made the Pro Bowl , completing 281 out of 451 passes for 3,049 yards , 22 touchdowns , and only 6 interceptions . Running back Michael Pittman led the team in rushing with 718 yards and one touchdown , and caught 59 passes for 477 yards . Pro Bowl fullback Mike Alstott had 548 rushing yards and 5 touchdowns , and also had 35 receptions for 242 yards and 2 touchdowns . Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5 touchdowns , while wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns .
  Fact 1.0: Even Gruden had trouble getting the offense in sync during his first year as Tampa Bay's head coach.
  Fact 1.1: In 2002, the Buccaneers ranked 25th in the league in total yards gained.
  Fact 1.2: The Buccaneers gained 5,222 total yards in 2002.
  Fact 1.3: Quarterback Brad Johnson made the Pro Bowl.
  Fact 1.4: Brad Johnson completed 281 of 451 passes for 3,049 yards.
  Fact 1.5: Brad Johnson threw 22 touchdowns.
  Fact 1.6: Brad Johnson threw only 6 interceptions.
  Fact 1.7: Running back Michael Pittman led the Buccaneers in rushing with 718 yards and one touchdown.
  Fact 1.8: Michael Pittman caught 59 passes for 477 yards.
  Fact 1.9: Pro Bowl fullback Mike Alstott had 548 rushing yards and 5 touchdowns.
  Fact 1.10: Mike Alstott had 35 receptions for 242 yards and 2 touchdowns.
  Fact 1.11: Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5 touchdowns.
  Fact 1.12: Wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns.

Retrieved items:
<item 1>
Super Bowl XXXVII
Gruden is `` traded '' to the Buccaneers ( edit ) Further information : 2002 Tampa Bay Buccaneers season Raiders owner Al Davis was known to have the lowest
salaries for coaches in the league , and Gruden was no exception . Instead of paying a high salary for Gruden , Davis opted to trade the rights for Gruden to
the Buccaneers in exchange for four draft picks , in a deal similar to what Patriots owner Robert Kraft made with the New York Jets to get head coach Bill
Belichick in 2000 . The Buccaneers ended up giving two first - round picks , two second - round picks and $8 million to the Raiders to get Gruden . Tampa Bay
was desperate to have someone rebuild their offense so it would complement their powerful defense in an attempt to win the Super Bowl . For most of their
history , the Buccaneers were regarded as losers , making the playoffs only three times in their first 20 seasons . But that changed when the team hired Tony
Dungy as head coach in 1996 .
</item 1>

<item 2>
Super Bowl XXXVII
Tampa Bay responded by moving the ball to the Oakland 9 - yard line on their ensuing drive , featuring a 24 - yard run by Pittman , but they came up empty after
Tupa fumbled the snap on a field goal attempt . A few plays later , Gannon threw a 48 - yard touchdown pass to wide receiver Jerry Rice with 6 : 06 left in the
game , cutting the Raiders deficit to 34 -- 21 . The two - point conversion failed when Jerry Porter caught the ball but landed out of bounds . Though there was
contact with a defender , the officials deemed the contact incidental rather than a force - out , and therefore that part of the play was non-reviewable . In an
attempt to prevent a Raiders comeback , the Buccaneers managed to run the clock down to 2 : 44 on their ensuing drive before being forced to punt .
</item 2>

<item 3>
Super Bowl XXXVII
However , on third down , Buccaneers safety Dexter Jackson intercepted Gannon 's pass at the 40 - yard line and returned it 9 - yards to near midfield . Then
nine plays after the turnover , Gramatica kicked his second field goal from 43 yards to give Tampa Bay a 6 -- 3 lead . Jackson intercepted another pass on the
Raiders ' next drive and returned it 25 yards to Oakland 's 45 - yard line , making Jackson the first player ever to record two interceptions in the first half
of the Super Bowl . However , the Buccaneers were unable to take advantage of the turnover and were forced to punt . Fortunately for Tampa Bay , they got a big
assist from their punter Tom Tupa , who managed to pin Oakland all the way back at their own 11 - yard line with his punt . The Raiders could not move the ball
either , losing 1 yard on 3 plays with their ensuing drive . Tampa Bay punt returner Karl Williams then returned Shane Lechler 's punt 25 yards , giving the
Buccaneers great field position at Oakland 's 27 - yard line .
</item 3>

<item 4>
Super Bowl XXXVII
Aided with Pittman 's gains of 6 and 19 yards , the Buccaneers scored their first touchdown on a 2 - yard run from fullback Mike Alstott , increasing their lead
to 13 -- 3 . Then with 3 : 45 left in the half , Tampa Bay drove 77 yards , assisted by a pair of catches by Alstott for 28 total yards . Johnson finished the
drive with a 5 - yard touchdown pass to wide receiver Keenan McCardell to give the Buccaneers a 20 -- 3 halftime lead . Third quarter ( edit ) Tampa Bay
continued to dominate the game for most of the third quarter . The Buccaneers forced the Raiders to punt on the opening drive of the second half . Next , Tampa
Bay marched 89 yards on a 14 - play drive that took 7 : 52 off the clock , and ended with Johnson 's 8 - yard touchdown pass to McCardell to increase their lead
to 27 -- 3 .
</item 4>

<item 5>
Super Bowl XXXVII
Then on third and 18 from the Oakland 29 - yard line , Tampa Bay linebacker Derrick Brooks intercepted a pass from Gannon and returned it 44 yards for a
touchdown , giving the Buccaneers a 41 -- 21 lead with only 1 : 18 left , and leading Buccaneers radio announcer Gene Deckerhoff to make his famous call of ``
The dagger 's in , we 're gon na win the Super Bowl ! '' . A few plays later , with the Raiders now playing for pride , Dwight Smith intercepted a tipped pass
and returned it 50 yards for a touchdown with only two seconds remaining . Gramatica kicked the extra point , and the Buccaneers were up 48 -- 21 . Raiders
defensive tackle Chris Cooper returned Gramatica 's kickoff 6 yards before being tackled by Jack Golden , ending the game . The Buccaneers won their first -
ever Super Bowl with a 48 - 21 victory . Gannon said after the game that his performance was `` nightmarish '' .
</item 5>

<item 6>
Super Bowl XXXVII
Quarterback Brad Johnson made the Pro Bowl , completing 281 out of 451 passes for 3,049 yards , 22 touchdowns , and only 6 interceptions . Running back Michael
Pittman led the team in rushing with 718 yards and one touchdown , and caught 59 passes for 477 yards . Pro Bowl fullback Mike Alstott had 548 rushing yards and
5 touchdowns , and also had 35 receptions for 242 yards and 2 touchdowns . Wide receiver Keyshawn Johnson led the team with 76 receptions for 1,088 yards and 5
touchdowns , while wide receiver Keenan McCardell had 61 receptions for 670 yards and 6 touchdowns . However , the Buccaneers ' defense was still the strength
of the team , leading the NFL in total defense ( 252.8 yards per game ) , pass defense ( 155.6 yards per game ) , points allowed ( 12.3 points per game ) ,
passing touchdowns allowed ( 10 ) , interceptions ( 31 ) , and opponent passer rating ( 48.4 ) . Brooks , Lynch , Sapp , and defensive end Simeon Rice all had
Pro Bowl years .
</item 6>

<item 7>
Super Bowl XXXVII
88.6 million viewers ) Market share 61 Cost of 30 - second commercial $2.1 million ← XXXVI Super Bowl XXXVIII → Super Bowl XXXVII was an American football game
between the American Football Conference ( AFC ) champion Oakland Raiders and the National Football Conference ( NFC ) champion Tampa Bay Buccaneers to decide
the National Football League ( NFL ) champion for the 2002 season . The Buccaneers defeated the Raiders by the score of 48 -- 21 , tied with Super Bowl XXXV for
the seventh largest Super Bowl margin of victory , and winning their first ever Super Bowl . The game , played on January 26 , 2003 at Qualcomm Stadium in San
Diego , California , was the sixth Super Bowl to be held a week after the conference championship games ( XVII , XXV , XXVIII , XXXIV , and XXXVI ) . It was
also the last Super Bowl played in the month of January . Super Bowl XXXVI was the first to be played in February , due to the NFL postponing games for a week
after the September 11 attacks . Starting with Super Bowl XXXVIII in 2004 , the Super Bowl has been permanently played in February .
</item 7>

<item 8>
Super Bowl XXXVII
) XLII ( 2008 ) XLIII ( 2009 ) 2010s XLIV ( 2010 ) XLV ( 2011 ) XLVI ( 2012 ) XLVII ( 2013 ) XLVIII ( 2014 ) XLIX ( 2015 ) 50 ( 2016 ) LI ( 2017 ) LII ( 2018 )
LIII ( 2019 ) 2020s LIV ( 2020 ) LV ( 2021 ) LVI ( 2022 ) People Champions Pre-Super Bowl NFL champions Head coaches Active head coach history Quarterbacks
Officials Awards , trophies , records Super Bowl ring Vince Lombardi Trophy Most Valuable Players Records Broadcast and production National anthem Halftime
Commercials USA Today Ad Meter Adbowl List Broadcast Network broadcasters Counterprogramming Lead - out programming Television ratings Super Bowl Sunday Curse
Tampa Bay Buccaneers Super Bowl XXXVII champions 7 Martín Gramática 9 Tom Tupa 10 Shaun King 11 Rob Johnson 14 Brad Johnson 19 Keyshawn Johnson 20 Ronde Barber
23 Jermaine Phillips 25 Brian Kelly 26 Dwight Smith 27 Aaron Stecker 30 Darian Barnes
</item 8>

<item 9>
Super Bowl XXXVII
But that changed when the team hired Tony Dungy as head coach in 1996 . Dungy , along with his defensive coordinator Monte Kiffin , rebuilt the defense around a
core group of players , such as defensive lineman Warren Sapp , linebacker Derrick Brooks , and defensive backs Ronde Barber and John Lynch . By 1997 , Tampa
Bay ranked 3rd in the league in total yards allowed , 2nd in 1998 , and 3rd in 2000 . With one of the best defenses in the league , Dungy helped guide the
Buccaneers to four playoff appearances in his six years as the team 's head coach . But the team always had one of the worst offenses in the league , and this
was a major factor in their playoff losses . Thus , Dungy was fired and replaced by Gruden . Still , even Gruden had trouble getting the offense in sync during
his first year as Tampa Bay 's head coach . In 2002 , the Buccaneers ranked 25th in the league in total yards gained ( 5,222 ) .
</item 9>

<item 10>
Super Bowl XXXVII
Gurley 91 Chuck Darby 92 Anthony McFarland 93 DeVone Claybrooks 94 Greg Spires 95 Ron Warner 96 Ellis Wyms 97 Simeon Rice 98 Corey Smith 99 Warren Sapp -- Onome
Ojo -- T.T. Toliver Head coach : Jon Gruden Coaches : Joe Barry Jeremy Bates Richard Bisaccia Michael Christianson Jay Gruden Monte Kiffin Richard Mann Rod
Marinelli Raheem Morris Bill Muir Johnny Parker Stan Parrish Mike Tomlin Art Valero Kirby Wilson Tampa Bay Buccaneers Founded in 1976 Based and headquartered in
Tampa , Florida Franchise Franchise Seasons History Coaches Players Expansion draft First - round draft picks Draft history Starting quarterbacks Broadcasters
Stadiums Tampa Stadium Raymond James Stadium Culture and lore Hugh Culverhouse Malcolm Glazer Tampa 2 Captain Fear Cheerleaders Snow Bowl A Triumph of the Heart
: The Ricky Bell Story Rivalries Carolina Panthers New Orleans Saints Miami Dolphins Playoff appearances ( 10 ) 1979 1981 1982 1997 1999 2000 2001 2002 2005
2007 Division championships ( 6 ) 1979 1981 1999
</item 10>

<item 11>
Super Bowl XXXVII
Better still for the Buccaneers was that Oakland had n't changed their audible - calling signals that Gruden himself had installed , thus tipping off plays
repeatedly . Johnson finished the game with 18 out of 34 completions for 215 yards and 2 touchdowns , with 1 interception , along with 10 rushing yards .
Pittman was the top rusher of the game with 129 yards . Alstott was the game 's second leading rusher with 15 yards and a touchdown , and had 5 receptions for
43 yards . Wide receiver Keyshawn Johnson was the Buccaneers ' leading receiver with 6 catches for 69 yards . Smith recorded 2 interceptions , 94 return yards ,
and 2 touchdowns . He also added another 23 yards on a kickoff return . Gannon finished the game 24 out of 44 for 272 yards and 2 touchdowns , but was
intercepted a Super Bowl record 5 times . Garner was their leading rusher , but with only 10 yards , and caught 7 passes for 51 yards . Rice was the Raiders '
leading receiver of the game with 5 catches for 77 yards and a touchdown .
</item 11>

<item 12>
Super Bowl XXXVII
South Florida Sun - Sentinel . Retrieved August 27 , 2012 . ^ Jump up to : `` Bucs stop here -- with a Super Bowl title '' . USA Today . January 26 , 2003 .
Retrieved August 27 , 2012 . Jump up ^ Pompei , Dan ( January 27 , 2003 ) . `` The best - laid plans : an inside look at how coach Jon Gruden and the Bucs
prepared themselves to be Super Bowl champions '' . The Sporting News . Archived from the original on August 19 , 2003 . Jump up ^ `` Super Bowl XXXVII --
National Football League Game Summary '' ( PDF ) . National Football League . January 26 , 2003 . Retrieved January 8 , 2017 . Jump up ^ Martin , Glen ; Asimov
, Nanette ; et al. ( January 27 , 2003 ) . `` Raider Rage : Oakland police no match for street mayhem '' . San Francisco Chronicle . p . A1 . Archived from the
original on February 10 , 2003 .
</item 12>

<item 13>
Super Bowl XXXVII
The Raiders came into the game as four - point favorites . However , the Tampa Bay defense dominated the contest . Oakland quarterback Rich Gannon threw a Super
Bowl record five interceptions , three of which were returned for touchdowns . The Buccaneers also sacked Gannon five times , and scored 34 consecutive points
to build a 34 -- 3 lead late in the third quarter . Tampa Bay safety Dexter Jackson , who had two of those interceptions and returned them for 34 yards , was
named Super Bowl MVP. Jackson became only the second safety and third defensive back named Super Bowl MVP .
</item 13>

<item 14>
Super Bowl XXXVII
Defensive back Tory James was also a big contributor with 4 interceptions . Playoffs ( edit ) Further information : 2002 -- 03 NFL playoffs The second - seeded
Buccaneers defeated the fourth - seeded San Francisco 49ers , 31 -- 6 , and the top - seeded Philadelphia Eagles on the road , 27 -- 10 , in the playoffs , to
make the Super Bowl for the first time in franchise history . Meanwhile , the top - seeded Raiders were victorious against the fourth - seeded New York Jets ,
30 -- 10 , and the second - seeded Tennessee Titans , 41 -- 24 . The Raiders won against the Titans through Gannon 's pass - oriented offense . Super Bowl
pre-game News ( edit ) The Raiders entered the game favored to win in their first Super Bowl in 19 years . They were also the first franchise to appear in the
Super Bowl in four different decades ( 1960s , 1970s , 1980s , 2000s ; the 1990s was the only decade that they did n't appear in the Super Bowl ) . However ,
much of the media hype surrounded the Gruden trade prior to the season .
</item 14>

<item 15>
Super Bowl XXXVII
This was the last Super Bowl until Super Bowl 50 to take place in California . It was the first and only time until Super Bowl XLVIII in Super Bowl history that
the league 's number one - ranked offense ( Raiders ) was pitted against the league 's number one - ranked defense ( Buccaneers ) . Super Bowl XXXVII is also
referred to as the `` Pirate Bowl '' , due to both teams ' pirate - themed names . The game is sometimes referred to as the `` Gruden Bowl '' , because the
primary storyline surrounding the game revolved around Jon Gruden . Gruden was the Raiders ' head coach from 1998 to 2001 , and then became the Buccaneers coach
in 2002 . Tampa Bay , `` Gruden 's new team '' , made their first Super Bowl appearance in team history after posting a 12 -- 4 regular season record . Oakland
, `` Gruden 's old team '' , advanced to their fifth Super Bowl after an 11 -- 5 regular season . This was also the first Super Bowl to feature two former
division rivals , as the Buccaneers and Raiders both played in the AFC West in 1976 .
</item 15>

<item 16>
Super Bowl XXXVII
Super Bowl XXXVII - wikipedia Super Bowl XXXVII Jump to : navigation , search Super Bowl XXXVII Oakland Raiders ( AFC ) Tampa Bay Buccaneers ( NFC ) 21 48 Total
OAK 0 6 12 21 TB 17 14 14 48 Date January 26 , 2003 ( 2003 - 01 - 26 ) Stadium Qualcomm Stadium , San Diego , California MVP Dexter Jackson , Safety Favorite
Raiders by 4 Referee Bill Carollo Attendance 67,603 Future Hall of Famers Buccaneers : Derrick Brooks , Warren Sapp Raiders : Al Davis ( owner / general manager
) , Tim Brown , Jerry Rice , Rod Woodson Ceremonies National anthem Dixie Chicks Coin toss 1972 Miami Dolphins : Don Shula , Bob Griese , Larry Csonka , Larry
Little , Jim Langer , Nick Buoniconti , Paul Warfield Halftime show Shania Twain , No Doubt , and Sting TV in the United States Network ABC Announcers Al
Michaels , John Madden , Melissa Stark and Lynn Swann Nielsen ratings 40.7 ( est .
</item 16>

<item 17>
Super Bowl XXXVII
Gannon said after the game that his performance was `` nightmarish '' . Box score ( edit ) Super Bowl XXXVII : Tampa Bay Buccaneers 48 , Oakland Raiders 21
Total Raiders ( AFC ) 0 6 12 21 Buccaneers ( NFC ) 17 14 14 48 at Qualcomm Stadium , San Diego , California Date : January 26 , 2003 Game time : 3 : 26 p.m. PST
Game weather : 81 ° F ( 27 ° C ) , sunny Super Bowl XXXVII Box Score ( hide ) Scoring summary Quarter Time Drive Team Scoring information Score Plays Yards TOP
OAK TB 10 : 40 7 14 2 : 55 OAK 40 - yard field goal by Sebastian Janikowski 0 7 : 51 9 58 2 : 49 TB 31 - yard field goal by Martín Gramática 11 : 16 9 26 3 : 53
TB 43 - yard field goal by Martín Gramática 6 6 : 24 27 2 : 02 TB Mike Alstott 2 - yard touchdown run ,
</item 17>

<item 18>
Super Bowl XXXVII
43 Zack Crockett 6 0 3.00 Rich Gannon 0 1.00 Raiders Receiving Rec Yds TD LG Target Charlie Garner 7 51 0 9 11 Jerry Rice 5 77 48t 8 Doug Jolley 5 59 0 25 7
Jerry Porter 62 39t 9 Tim Brown 9 0 9 Jon Ritchie 7 0 7 Tyrone Wheatley 7 0 7 Marcus Knight 0 0 0 0 Buccaneers Passing C / ATT Yds TD INT Rating Brad Johnson 18
/ 34 215 79.9 Buccaneers Rushing Car Yds TD LG Yds / Car Michael Pittman 29 124 0 24 4.28 Mike Alstott 10 15 5 1.50 Brad Johnson 10 0 10 10.00 Aaron Stecker 0
1.00 Tom Tupa 0 0 0 0.00 Buccaneers Receiving Rec Yds TD LG Target Keyshawn Johnson 6 69 0 18 11 Mike Alstott 5 43 0 16 8 Joe
</item 18>

<item 19>
Super Bowl XXXVII
January 15 , 2003 . Retrieved August 27 , 2012 . Jump up ^ Mitchell , Fred ( January 27 , 2003 ) . `` In their fashion , Bucs fans laugh '' . Chicago Tribune .
Retrieved August 27 , 2012 . Jump up ^ Vivinetto , Gina ( January 27 , 2003 ) . `` Super Bowl XXXVII : Superstars belt out favorites , or lip synch them '' .
St. Petersburg Times . ^ Jump up to : George , Thomas ( January 27 , 2003 ) . `` Bucs steal the treasure '' . The New York Times . Retrieved August 27 , 2012 .
^ Jump up to : `` Tampa Bay Buccaneers 48 vs. Oakland Raiders 21 '' . pro-football - reference . Retrieved August 27 , 2012 . Jump up ^ Cunningham , Michael ;
Skolnick , Ethan J. ( January 27 , 2003 ) . `` Treu Gets The Call In Robbins ' Absence '' . South Florida Sun - Sentinel .
</item 19>

<item 20>
Graph query row:
person: Brad Johnson
event: Super Bowl XXXVII
team: Tampa Bay Buccaneers
participation: PARTICIPATED_IN
result: None
outcome: None
team_role: None
</item 20>
=== END ITEM id=e52186524fb6e142 ===

=== ITEM id=88e5fca3236f1ed4 ===
Gold sentences and facts:
Sentence 0: Dean Mills Reservoir is a small water reservoir to the north of the town of Bolton, Greater Manchester located high on the slopes of Winter Hill.
  Fact 0.0: Dean Mills Reservoir is a small water reservoir.
  Fact 0.1: Dean Mills Reservoir is north of the town of Bolton, Greater Manchester.
  Fact 0.2: Dean Mills Reservoir is located high on the slopes of Winter Hill.
Sentence 1:  It is located on Rivington Moor, Chorley and is 1496 ft high.
  Fact 1.0: Dean Mills Reservoir is located on Rivington Moor, Chorley.
  Fact 1.1: Dean Mills Reservoir is 1496 ft high.

Retrieved items:
<item 1>
Colne
Colne is a town and civil parish in Lancashire, England, six miles north-east of Burnley, 25 miles east of Preston, 25 miles north of Manchester and 30 miles
west of Leeds.

 It is a market town and the cross allowing a market to be held there dates to the 15th century.

 The cross was originally in the Parish Church yard, but has been relocated in Market St, the main road through the town centre.
</item 1>

<item 2>
North York Ski Centre
North York Ski Centre (also known as the Earl Bales Ski & Snowboard Centre) is a small alpine skiing hill located in Earl Bales Park, close to the intersection
of Bathurst Street and Sheppard Avenue in Toronto.

 It features one quad chair and a rope tow, serving three intermediate slopes and one beginner slope.

 It is one of two ski hills located within the boundaries of Toronto, the other being the Centennial Park.

 The hills is a natural formation from the edge of the Don River.
</item 2>

<item 3>
Fisher Hill Reservoir
The Fisher Hill Reservoir and Gatehouse are a historic element of the public water supply for the Greater Boston area.

 The reservoir was located on Fisher Road between Hyslop and Channing Roads in Brookline, Massachusetts, and is now the site of Fisher Hill Reservoir Park.

 It was built in 1886-87 as an early component of the Boston Water Board's expansion of its high service system.

 The gatehouse may have been designed by Arthur Vinal, who also designed the high pumping station at Chestnut Hill Reservoir.

 It is a two-story Richardsonian Romanesque structure, with its first floor finished in stone and its second in brick.

 Brownstone trim is used on the windows and corner quoins, and the voussoirs which form the arches on the first floor.

 There are pipes to the reservoir and down to Chestnut Hill, and gates for controlling access to local the distribution network.

 The building was taken out of service in the 1950s.
</item 3>

<item 4>
Dean Mills Reservoir
Dean Mills Reservoir is a small water reservoir to the north of the town of Bolton, Greater Manchester located high on the slopes of Winter Hill.
</item 4>

<item 5>
Oakland Mills, New Jersey
Oakland Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The area is named for Oakland Mill, a mill along the Manalapan Brook operated by the Boo family.

 Some areas within the Manalapan Brook valley and surround forestland are preserved while the remainder of the area surrounding Oakland Mills has since been
developed into housing developments.
</item 5>

<item 6>
Daniel Mills (biologist)
Daniel Simon Mills, FRCVS (born 21 Aug 1966) is an English biologist and the UK's first Professor of Veterinary Behavioural Medicine based at the University of
Lincoln, United Kingdom.

 He attended St Edmund's College, Ware before studying at the University of Bristol where he received his BVSc degree and completed his Ph.D. degree in animal
behaviour from De Montfort University.

 After some time spent in general practice, he became a Lecturer, Senior Lecturer and Principal Lecturer in animal behaviour at De Montfort University, and
subsequently the University of Lincoln, where he has been Head of the Department of Biological Sciences.

 His research has focused on the assessment of emotion in companion animals and the use of semiochemicals to manage their problem behaviour (pheromonatherapy).
</item 6>

<item 7>
Toorourrong Reservoir
Toorourrong Reservoir is a small water supply reservoir located on the southern slopes of the Great Dividing Range approximately 40 km north of Melbourne,
Victoria, Australia.

 The reservoir is formed by the Toorourrong Dam across the Plenty River, and an interbasin transfer.

 The dam is operated by Melbourne Water and the reservoir forms part of the Melbourne water supply system.

 Water from the Toorourrong Reservoir flows by aqueduct to the Yan Yean Reservoir.
</item 7>

<item 8>
Milford High School (Massachusetts)
Milford High School (also known as MHS) is the secondary school for the district of Milford, Massachusetts, Milford Public Schools.

 It is one choice for Milford students to attend high school.

 Another is Blackstone Valley Regional Vocational Technical High School.

 The principal is Mr. Joshua Otlin.

 The assistant principals are Ms. Sissela Tucker (House A) and Mr. Richard Piergustavo (House B).
</item 8>

<item 9>
Moel y Gydros
Moel y Gydros (English: Bare Hill of Gydros ) is a hill located just outside the Snowdonia National Park on the Gwynedd / Conwy border in North Wales.

 The B4501, Frongoch to Cerrigydrudion road skirts the hills lower slopes.
</item 9>

<item 10>
Electoral district of Bass
The Electoral district of Bass is an electoral district of the Victorian Legislative Assembly.

 It covers an area of 1,383 sqkm south east of Melbourne, stretching from outer suburban Pakenham through rural areas to the coast at Inverloch and Phillip
Island.

 It includes the towns of Bass, Cape Patterson, Corinella, Cowes, Grantville, Inverloch, Kilcunda, Koo Wee Rup, Lang Lang, Rhyll, San Remo, Ventnor, Wonthaggi,
and part of suburban Pakenham.

 It lies within the Eastern Victoria Region of the upper house, the Legislative Council.
</item 10>

<item 11>
Collins Ferry Historic District
The Collins Ferry Historic District encompasses two historic farmsteads, as well as a mill and ferry site on the Staunton River in rural northern Halifax
County, Virginia, west of Brookneal.

 The district covers 768 acre , extending south from the river roughly to Bull Creek Road, and westward from the mouth of Buffalo Creek, which roughly bisects
the district.

 The Collins Farm, which is located at the end of McKeever's Trail, includes one of Halifax County's best-preserved Federal style plantation houses, built c.
1810 and located on a bluff overlooking the creek.

 The Collins Farm includes 19th century farm outbuildings, the family cemetery, a mill site along the river, and the site where stones for the mill's
construction and grinding stones were quarried.

 The Hubbard Farm is located south and east of the Collins Farm, and is accessed via a private drive that forms part of the historic road leading to Collins
Ferry.

 Hubbard Farm includes a Greek Revival farmhouse built in 1856, and also includes 19th century outbuildings, a family cemetery, and the remains of a slave
quarters.
</item 11>

<item 12>
Arnold Mills Historic District
Arnold Mills Historic District is a historic district encompassing a modest 19th-century mill village in eastern Cumberland, Rhode Island.

 The district lies along the Nate Whipple Highway (Rhode Island Route 120) and Sneech Pond Road, south of the Arnold Mills Reservoir.

 Sneech Pond Road was formerly the major east-west highway through the area prior to the construction of the Nate Whipple Highway in the 1960s.

 The Arnold Mills village is in part bisected by Abbott Run, the stream which serves as the outlet of the reservoir; Sneech Pond Road crosses the run on an
early 20th-century steel Pratt pony truss, now closed to vehicular traffic.

 The houses along this road generally date from the late 18th to mid-19th century, and mainly reflect Federal and Greek Revival styling.

 The most prominent structure in the district is the Arnold Mills United Methodist Church, located at the western end of the district on Nate Whipple Highway;
it was built 1825-27 and remodeled in 1846.
</item 12>

<item 13>
Winter Hill (North West England)
Winter Hill is a hill on the border of the boroughs of Chorley, Blackburn with Darwen and Bolton, in North West England.

 It is located on Rivington Moor, Chorley and is 1496 ft high.

 Part of the West Pennine Moors, it is a popular walking area, and has been the site of mining activity, aeroplane disasters and murders.
</item 13>

<item 14>
Crystal Lake (Gilmanton, New Hampshire)
Crystal Lake is a 455 acre water body located in Belknap County in the Lakes Region of central New Hampshire, United States, in the town of Gilmanton.

 Crystal Lake is at the head of the Suncook River watershed.

 Water flows into Crystal Lake from the Belknap Range through Manning and Sunset lakes to the north.

 Water from Manning Lake enters Crystal Lake via Nelson Brook.

 Other waterways flowing into Crystal Lake include Wasson Brook and Mill Brook.

 Water flows out of a dam from the southern end of Crystal Lake via the Suncook Lakes and Suncook River to the Merrimack River.

 Shoreline development along Crystal Lake consists primarily of summer cottages, with a few year-round residents.

 Belknap Mountain and Mount Major can be seen from the shoreline.
</item 14>

<item 15>
Brierley Hill
Brierley Hill is a small town and electoral ward of the Dudley Metropolitan Borough, in the West Midlands of England, and is situated approximately 2.5 miles
south of central Dudley and 2 miles north of Stourbridge.

 Part of the Black Country, and in a heavily industrialised area of the Dudley Borough, it has a population of 13,935 at the 2011 census, and is best known for
glass and steel manufacturing, although the industry has declined considerably since the 1970s.

 One of the largest factories in the area was the Round Oak Steelworks, which was closed down and redeveloped in the 1980s to become the Merry Hill Shopping
Centre.

 Brierley Hill was originally in Staffordshire, but is now part of the West Midlands metropolitan county since its creation in 1974.
</item 15>

<item 16>
Lakes Region (New Hampshire)
The Lakes Region of New Hampshire is the mid-state region surrounding Lake Winnipesaukee, Winnisquam Lake, Squam Lake, and Newfound Lake.

 The area comprises all of Belknap County, the southern portion of Carroll County, the eastern portion of Grafton County, and the northern portions of Strafford
County and Merrimack County.

 The largest municipality is the city of Laconia.
</item 16>

<item 17>
Taylors Mills, New Jersey
Taylors Mills is an unincorporated community located within Manalapan Township in Monmouth County, New Jersey, United States.

 The main road that runs through the area is named for the community, Taylors Mills Road.
</item 17>

<item 18>
Alpine National Park
The Alpine National Park is a national park located in the Central Highlands and Alpine regions of Victoria, Australia.

 The 646000 ha national park is located northeast of Melbourne.

 It is the largest National Park in Victoria, and covers much of the higher areas of the Great Dividing Range in Victoria, including Victoria's highest point,
Mount Bogong at 1986 m and the associated subalpine woodland and grassland of the Bogong High Plains.

 The park's north-eastern boundary is along the border with New South Wales, where it abuts the Kosciuszko National Park.

 On 7 November 2008 the Alpine National Park was added to the Australian National Heritage List as one of eleven areas constituting the Australian Alps National
Parks and Reserves.
</item 18>

<item 19>
Minster Pool
Minster Pool is a reservoir located between Bird Street and Dam Street in the heart of the city of Lichfield, Staffordshire in the United Kingdom.

 The pool lies directly south of Lichfield Cathedral and historically has been important to the defence of the Cathedral Close.

 The pool was originally formed in the 11th century when a boggy stream was dammed at its eastern end to drive a mill on Dam Street.

 The pool was used as a mill pond and fishery until 1856 when the mill was demolished; it has since been retained for public amenity.
</item 19>

<item 20>
Bromley Mountain
Bromley Mountain is located in southern Vermont, United States and is part of the Green Mountains.

 It is located in Bennington County, seven miles (11 km) east of Manchester, Vermont and just west of Peru, Vermont.

 It is a popular destination for skiing and snowboarding.
</item 20>
=== END ITEM id=88e5fca3236f1ed4 ===
