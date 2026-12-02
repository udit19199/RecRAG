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

=== ITEM id=25f31795674de0d2 ===
Gold sentences and facts:
Sentence 0: The Compromise of 1877 was an informal , unwritten deal that settled the intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina , Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient .
  Fact 0.0: The Compromise of 1877 was an informal, unwritten deal.
  Fact 0.1: The Compromise of 1877 settled the intensely disputed 1876 U.S. presidential election.
  Fact 0.2: The Compromise resulted in the United States federal government pulling the last troops out of the South.
  Fact 0.3: The Compromise formally ended the Reconstruction Era.
  Fact 0.4: Through the Compromise, Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden.
  Fact 0.5: The White House was awarded to Hayes on the understanding that Hayes would remove the federal troops.
  Fact 0.6: The federal troops' support was essential for the survival of Republican state governments in South Carolina, Florida and Louisiana.
  Fact 0.7: The compromise involved Democrats who controlled the House of Representatives.
  Fact 0.8: The compromise involved the Democrats allowing the decision of the Electoral Commission to take effect.
  Fact 0.9: The outgoing president, Republican Ulysses S. Grant, removed the soldiers from Florida.
  Fact 0.10: As president, Rutherford B. Hayes removed the remaining troops from South Carolina.
  Fact 0.11: As president, Rutherford B. Hayes removed the remaining troops from Louisiana.
  Fact 0.12: When the troops left, many white Republicans also left.
  Fact 0.13: When the troops left, the 'Redeemer' Democrats took control.
  Fact 0.14: The 'Redeemer' Democrats already dominated other state governments in the South.
  Fact 0.15: What was exactly agreed in the Compromise of 1877 is somewhat contested.
  Fact 0.16: The documentation of the Compromise of 1877 is insufficient.

Retrieved items:
<item 1>
Compromise of 1877
Compromise of 1877 - wikipedia Compromise of 1877 Jump to : navigation , search A political cartoon by Joseph Keppler depicts Roscoe Conkling as a character
Mephistopheles ( the Devil ) while Rutherford B. Hayes strolls off with the prize of the `` Solid South '' depicted as a woman . The caption quotes Goethe : ``
Unto that Power he doth belong Which only doeth Right while ever willing Wrong . '' The Compromise of 1877 was an informal , unwritten deal that settled the
intensely disputed 1876 U.S. presidential election . It resulted in the United States federal government pulling the last troops out of the South , and formally
ended the Reconstruction Era . Through the Compromise , Republican Rutherford B. Hayes was awarded the White House over Democrat Samuel J. Tilden on the
understanding that Hayes would remove the federal troops whose support was essential for the survival of Republican state governments in South Carolina ,
Florida and Louisiana . The compromise involved Democrats who controlled the House of Representatives allowing the decision of the Electoral Commission to take
effect . The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida .
</item 1>

<item 2>
Compromise of 1877
References ( edit ) Jump up ^ Michael Les Benedict , `` Southern Democrats in the Crisis of 1876 - 1877 : A Reconsideration of Reunion and Reaction . '' Journal
of Southern History ( 1980 ) : 489 - 524 . in JSTOR Jump up ^ Jones , Stephen A. ; Freedman , Eric ( 2011 ) . Presidents and Black America . CQ Press . p. 218 .
ISBN 9781608710089 . In an eleventh - hour compromise between party leaders - considered the `` Great Betrayal '' by many blacks and southern Republicans ...
Jump up ^ Woodward , C. Vann ( 1966 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Boston : Little , Brown and Company . pp.
169 -- 171 . Jump up ^ Donald Richard Deskins ; Hanes Walton ; Sherman C. Puckett ( 2010 ) . Presidential Elections , 1789 - 2008 : County , State , and
National Mapping of Election Data . U of Michigan Press . p. 211 .
</item 2>

<item 3>
Compromise of 1877
The outgoing president , Republican Ulysses S. Grant , removed the soldiers from Florida . As president , Hayes removed the remaining troops from South Carolina
and Louisiana . As soon as the troops left , many white Republicans also left , and the `` Redeemer '' Democrats took control . They already dominated other
state governments in the South . What was exactly agreed is somewhat contested as the documentation is insufficient . Black Republicans felt betrayed as they
lost power and were subject to discrimination and harassment to suppress their voting . by 1905 most black men were effectively disenfranchised by state
legislatures in every southern state . Contents ( hide ) 1 Terms of compromise 2 Results 3 Interpretations 4 References 5 Further reading 6 External links Terms
of compromise ( edit ) The compromise essentially stated that Southern Democrats would acknowledge Hayes as president , but only on the understanding that
Republicans would meet certain demands . The following elements are generally said to be the points of the compromise : The removal of all U.S. military forces
from the former Confederate states . At the time , U.S.
</item 3>

<item 4>
Compromise of 1877
military forces from the former Confederate states . At the time , U.S. troops remained in only Louisiana , South Carolina , and Florida , but the Compromise
completed their withdrawal from the region . The appointment of at least one Southern Democrat to Hayes ' cabinet . ( David M. Key of Tennessee was appointed as
Postmaster General . ) The construction of another transcontinental railroad using the Texas and Pacific in the South ( this had been part of the `` Scott Plan
, '' proposed by Thomas A. Scott of the Pennsylvania Railroad ; he had initiated negotiations resulting in the final compromise ) . Legislation to help
industrialize the South and restore its economy following Reconstruction and the Civil War . The right to deal with blacks without northern interference . In
exchange , Democrats would accept the Republican Hayes as president by not employing the filibuster during the joint session of Congress needed to confirm the
election . Results ( edit ) After the Compromise , a few Democrats complained loudly that Tilden had been cheated . There was talk of forming armed units that
would march on Washington , but President Grant was ready for that . He tightened military security , and nobody marched on Washington . Hayes was peacefully
inaugurated .
</item 4>

<item 5>
Compromise of 1877
( Registration required ( help ) ) . Polakoff , Keith Ian . The Politics of Inertia : The Election of 1876 and the End of Reconstruction ( 1973 ) Riddleberger ,
Patrick W. ( 1960 ) . `` The Radicals ' Abandonment of the Negro During Reconstruction '' . The Journal of Negro History . 45 ( 2 ) : 88 -- 102 . doi : 10.2307
/ 2716572 . JSTOR 2716572 -- via JSTOR . Simpson , Brooks D. `` Ulysses S. Grant and the Electoral Crisis of 1876 - 1877 , '' Hayes Historical Journal ( 1992 )
11 # 2 pp 5 -- 22 . Woodward , C. Vann ( 1951 ) . Reunion and Reaction : The Compromise of 1877 and the End of Reconstruction . Oxford University Press .
External links ( edit ) Samueltilden.com : History of Samuel J. Tilden website Rbhayes.org : R.B.
</item 5>

<item 6>
Compromise of 1877
Downs explores how Mexicanization was roundly rejected and stability was achieved . Whatever deals may or may not have taken place on the side , in formal legal
terms , the election of 1876 was not decided by such acts , but by the official vote of Congress to accept the recommendations of the Electoral Commission they
themselves had set up as a way out of the election impasse . The expectation in setting up the committee had been that its decisions would be accepted by
Congress . It was only when certain Democrats disagreed with the commission 's decisions in favor of Hayes that this arrangement was jeopardized . This
Democratic group threatened a filibuster ( opposed by Republicans and Congressional Democratic leadership as well ) that would prevent the agreed - upon vote
from taking place . Discussions of the points in the alleged compromise were related to persuading key Democrats against accepting a filibuster . The very
threat of a filibuster -- a measure used by a minority to prevent a vote -- indicates that there were already sufficient votes for accepting the commission 's
recommendations .
</item 6>

<item 7>
Compromise of 1877
They met secretly at Wormley 's Hotel in Washington to forge a compromise with aid to internal improvements : bridges , canals and railroads wanted by the South
. But Peskin notes that no serious federal effort was made after Hayes took office to fund a railroad or provide other federal aid for improvements . An
opposing interest group representing the Southern Pacific actually thwarted Scott 's proposed Texas and Pacific scheme , and ultimately ran its own line to New
Orleans . Some historians , such as Allan Peskin , argue that the assurances offered to some Southern Democrats to prevent a filibuster were not a compromise
but a foregone conclusion , as Tilden did not command sufficient support . Peskin admits that Woodward 's interpretation had become almost universally accepted
in the nearly quarter century since he had published it . As not all terms of the agreement were met , Peskin believes there was really no deal between the
North and South in 1877 . He also suggests that Northern Democrats were more significant in quashing the filibuster than those from the South . For instance ,
Samuel J. Randall ( D - Pennsylvania ) was Speaker of the House and prevented the filibuster .
</item 7>

<item 8>
Compromise of 1877
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 8>

<item 9>
Compromise of 1877
He tightened military security , and nobody marched on Washington . Hayes was peacefully inaugurated . Points 1 and 2 of the compromise took effect . Hayes had
already announced his support for the restoration of `` home rule , '' which would involve federal troop removal , before the election . It was not unusual ,
nor unexpected , for a president , especially one so narrowly elected , to select a cabinet member favored by the other party . Points 3 and 4 were never
enacted ; it is possible there was no firm agreement about them . Whether by informal deal or simply reassurances already in line with Hayes 's announced plans
, talks with Southern Democrats satisfied the worries of many . This prevented a Congressional filibuster that had threatened to extend resolution of the
election dispute beyond Inauguration Day 1877 . Interpretations ( edit ) C. Vann Woodward ( 1951 ) argued for an economic interpretation , saying that emerging
business and industry interests of the New South found common ground with Republican businessmen , particularly with the railroads .
</item 9>

<item 10>
Compromise of 1877
( Oxford University Press , 1982 ) pp. 417 -- 50 . Downs , Gregory P. ( 2012 ) . `` The Mexicanization of American Politics : The United States ' Transnational
Path from Civil War to Stabilization '' . The American Historical Review . 117 ( 2 ) : 387 -- 409 . doi : 10.1086 / ahr. 117.2. 387 . Frantz , Edward O . The
Door of Hope : Republican Presidents and the First Southern Strategy , 1877 -- 1933 ( University Press of Florida . 2011 ) Peskin , Allan ( 1973 ) . `` Was
There a Compromise of 1877 '' . The Journal of American History . 60 ( 1 ) : 63 -- 75 . doi : 10.2307 / 2936329 . ISSN 1936 - 0967 . JSTOR 2936329 -- via JSTOR
. ( Registration required ( help ) ) . Polakoff , Keith Ian .
</item 10>
=== END ITEM id=25f31795674de0d2 ===

=== ITEM id=de54d8ca1c2bcf2f ===
Gold sentences and facts:
Sentence 0: The right-most label conveys the top - level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right . For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain name may not necessarily be valid as a hostname .
  Fact 0.0: The right-most label of a domain name conveys the top-level domain.
  Fact 0.1: In www.example.com, the top-level domain is com.
  Fact 0.2: The hierarchy of domains descends from the right label to the left label in the name.
  Fact 0.3: Each label to the left specifies a subdivision, or subdomain, of the domain to its right.
  Fact 0.4: The label example specifies the node example.com as a subdomain of the com domain.
  Fact 0.5: The label www creates www.example.com, a subdomain of example.com.
  Fact 0.6: Each label may contain from 1 to 63 octets.
  Fact 0.7: The empty label is reserved for the root node.
  Fact 0.8: When fully qualified, the root node is expressed as the empty label terminated by a dot.
  Fact 0.9: The full domain name may not exceed a total length of 253 ASCII characters in its textual representation.
  Fact 0.10: When using a single character per label, the limit is 127 levels.
  Fact 0.11: 127 characters plus 126 dots have a total length of 253.
  Fact 0.12: In practice, some domain registries may have shorter limits.
  Fact 0.13: A hostname is a domain name that has at least one associated IP address.
  Fact 0.14: The domain names www.example.com and example.com are also hostnames.
  Fact 0.15: The com domain is not a hostname.
  Fact 0.16: Other top-level domains, particularly country code top-level domains, may have an IP address.
  Fact 0.17: If another top-level domain has an IP address, it is also a hostname.
  Fact 0.18: Hostnames impose restrictions on the characters allowed in the corresponding domain name.
  Fact 0.19: A valid hostname is also a valid domain name.
  Fact 0.20: A valid domain name may not necessarily be valid as a hostname.

Retrieved items:
<item 1>
Domain name
Domain name space Today , the Internet Corporation for Assigned Names and Numbers ( ICANN ) manages the top - level development and architecture of the Internet
domain name space . It authorizes domain name registrars , through which domain names may be registered and reassigned . The hierarchical domain name system ,
organized into zones , each served by domain name servers . The domain name space consists of a tree of domain names . Each node in the tree holds information
associated with the domain name . The tree sub-divides into zones beginning at the DNS root zone . Domain name syntax A domain name consists of one or more
parts , technically called labels , that are conventionally concatenated , and delimited by dots , such as example.com . The right-most label conveys the top -
level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the
left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right .
</item 1>

<item 2>
Domain name
Below these levels , the next domain name component has been used to designate a particular host server . Therefore , ftp.example.com might be an FTP server ,
www.example.com would be a World Wide Web server , and mail.example.com could be an email server , each intended to perform only the implied function . Modern
technology allows multiple physical servers with either different ( cf . load balancing ) or even identical addresses ( cf . anycast ) to serve a single
hostname or domain name , or multiple domain names to be served by a single computer . The latter is very popular in Web hosting service centers , where service
providers host the websites of many organizations on just a few servers . The hierarchical DNS labels or components of domain names are separated in a fully
qualified name by the full stop ( dot , . ) . Internationalized domain names Main article : Internationalized domain name The character set allowed in the
Domain Name System is based on ASCII and does not allow the representation of names and words of many languages in their native scripts or alphabets . ICANN
approved the Internationalized domain name ( IDNA ) system , which maps Unicode strings used in application user interfaces into the valid DNS character set by
an encoding called Punycode .
</item 2>

<item 3>
Domain name
Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain
name may not necessarily be valid as a hostname . Top - level domains The top - level domains ( TLDs ) such as com , net and org are the highest level of domain
names of the Internet . Top - level domains form the DNS root zone of the hierarchical Domain Name System . Every domain name ends with a top - level domain
label . When the Domain Name System was devised in the 1980s , the domain name space was divided into two main groups of domains . The country code top - level
domains ( ccTLD ) were primarily based on the two - character territory codes of ISO - 3166 country abbreviations . In addition , a group of seven generic top -
level domains ( gTLD ) was implemented which represented a set of categories of names and multi-organizations . These were the domains gov , edu , com , mil ,
org , net , and int . During the growth of the Internet , it became desirable to create additional generic top - level domains .
</item 3>

<item 4>
Domain name
Domain name - wikipedia Domain name Jump to : navigation , search This article is about domain names in the Internet . For other uses , see Domain . The
hierarchy of labels in a fully qualified domain name . A domain name is an identification string that defines a realm of administrative autonomy , authority or
control within the Internet . Domain names are formed by the rules and procedures of the Domain Name System ( DNS ) . Any name registered in the DNS is a domain
name . Domain names are used in various networking contexts and for application - specific naming and addressing purposes . In general , a domain name
represents an Internet Protocol ( IP ) resource , such as a personal computer used to access the Internet , a server computer hosting a web site , or the web
site itself or any other service communicated via the Internet . In 2017 , 330.6 million domain names had been registered . Domain names are organized in
subordinate levels ( subdomains ) of the DNS root domain , which is nameless .
</item 4>

<item 5>
Domain name
For special purposes , such as network testing , documentation , and other applications , IANA also reserves a set of special - use domain names . This list
contains domain names such as example , local , localhost , and test . Other top - level domain names containing trade marks are registered for corporate use .
Cases include brands such as BMW , Google , and Canon . Second - level and lower level domains Below the top - level domains in the domain name hierarchy are
the second - level domain ( SLD ) names . These are the names directly to the left of . com , . net , and the other top - level domains . As an example , in the
domain example.co.uk , co is the second - level domain . Next are third - level domains , which are written immediately to the left of a second - level domain .
There can be fourth - and fifth - level domains , and so on , with virtually no limitation . An example of an operational domain name with four levels of domain
labels is sos.state.oh.us . Each label is separated by a full stop ( dot ) . '
</item 5>

<item 6>
Domain name
Each label is separated by a full stop ( dot ) . ' sos ' is said to be a sub-domain of ' state.oh.us ' , and ' state ' a sub-domain of ' oh.us ' , etc . In
general , subdomains are domains subordinate to their parent domain . An example of very deep levels of subdomain ordering are the IPv6 reverse resolution DNS
zones , e.g. , 1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.ip6.arpa , which is the reverse DNS resolution domain name for the IP address of
a loopback interface , or the localhost name . Second - level ( or lower - level , depending on the established parent hierarchy ) domain names are often
created based on the name of a company ( e.g. , bbc.co.uk ) , product or service ( e.g. hotmail.com ) . Below these levels , the next domain name component has
been used to designate a particular host server .
</item 6>

<item 7>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 7>

<item 8>
Domain name
Labels are always separated by the full stop ( period ) character in the textual name representation . Business models Domain names are often seen in analogy to
real estate in that domain names are foundations on which a website can be built , and the highest quality domain names , like sought - after real estate , tend
to carry significant value , usually due to their online brand - building potential , use in advertising , search engine optimization , and many other criteria
. A few companies have offered low - cost , below - cost or even free domain registration with a variety of models adopted to recoup the costs to the provider .
These usually require that domains be hosted on their website within a framework or portal that includes advertising wrapped around the domain holder 's content
, revenue from which allows the provider to recoup the costs . Domain registrations were free of charge when the DNS was new . A domain holder may provide
infinite number of subdomains in their domain . For example , the owner of example.org could provide subdomains such as foo.example.org and foo.bar.example.org
to interested parties . Many desirable domain names are already assigned and users must search for other acceptable names , using Web - based search features ,
or WHOIS and dig operating system tools .
</item 8>

<item 9>
Domain name
Host names appear as a component in Uniform Resource Locators ( URLs ) for Internet resources such as web sites ( e.g. , en.wikipedia.org ) . Domain names are
also used as simple identification labels to indicate ownership or control of a resource . Such examples are the realm identifiers used in the Session
Initiation Protocol ( SIP ) , the Domain Keys used to verify DNS domains in e-mail systems , and in many other Uniform Resource Identifiers ( URIs ) . An
important function of domain names is to provide easily recognizable and memorizable names to numerically addressed Internet resources . This abstraction allows
any resource to be moved to a different physical location in the address topology of the network , globally or locally in an intranet . Such a move usually
requires changing the IP address of a resource and the corresponding translation of this IP address to and from its domain name . Domain names are used to
establish a unique identity . Organizations can choose a domain name that corresponds to their name , helping Internet users to reach them easily . A generic
domain is a name that defines a general category , rather than a specific or personal instance , for example , the name of an industry , rather than a company
name .
</item 9>

<item 10>
Domain name
The first - level set of domain names are the top - level domains ( TLDs ) , including the generic top - level domains ( gTLDs ) , such as the prominent domains
com , info , net , edu , and org , and the country code top - level domains ( ccTLDs ) . Below these top - level domains in the DNS hierarchy are the second -
level and third - level domain names that are typically open for reservation by end - users who wish to connect local area networks to the Internet , create
other publicly accessible Internet resources or run web sites . The registration of these domain names is usually administered by domain name registrars who
sell their services to the public . A fully qualified domain name ( FQDN ) is a domain name that is completely specified with all labels in the hierarchy of the
DNS , having no parts omitted . Labels in the Domain Name System are case - insensitive , and may therefore be written in any desired capitalization method ,
but most commonly domain names are written in lowercase in technical contexts .
</item 10>
=== END ITEM id=de54d8ca1c2bcf2f ===

=== ITEM id=6bfeb398d4575833 ===
Gold sentences and facts:
Sentence 0: The Director of the United States Mint is the head of the United States Mint . The position is currently vacant . Since January 20 , 2017 , the senior career official at the Mint has been Acting Principal Deputy Director David Motl .
  Fact 0.0: The Director of the United States Mint is the head of the United States Mint.
  Fact 0.1: The position of Director of the United States Mint is currently vacant.
  Fact 0.2: Since January 20, 2017, the senior career official at the Mint has been David Motl.
  Fact 0.3: David Motl is the Acting Principal Deputy Director.
Sentence 1: Name Assumed Office Left Office President Appointed By David Rittenhouse April 1792 June 1795 George Washington Henry William de Saussure July 1795 October 1795 Elias Boudinot October 1795 July 1805 Robert Patterson January 1806 July 1824 Thomas Jefferson Samuel Moore July 1824 July 1835 James Monroe Robert M. Patterson May 1835 July 1851 Andrew Jackson George Nicholas Eckert July 1851 April 1853 Millard Fillmore Thomas M. Pettit April 1853 May 1853 Franklin Pierce James Ross Snowden June 1853 May 1861 James Pollock May 1861 September 1866 Abraham Lincoln William Millward October 1866 April 1867 Andrew Johnson Henry Linderman April 1867 May 1869 James Pollock May 1869 March 1873 Ulysses S. Grant Henry Linderman April 1873 December 1878 Horatio C. Burchard February 1879 June 1885 Rutherford B. Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O. Leech October 1889 May 1893 Benjamin Harrison Robert E. Preston November 1893 February 1898 Grover Cleveland George E. Roberts February 1898 July 1907 William McKinley Frank A. Leach September 1907 August 1909 Theodore Roosevelt A. Piatt Andrew November 1909 June 1910 William Howard Taft George E. Roberts July 1910 November 1914 Robert W. Woolley March 1915 July 1916 Woodrow Wilson F.H. von Engelken September 1916 March 1917 Raymond T. Baker March 1917 March 1922 Frank Edgar Scobey March 1922 September 1923 Warren G. Harding Robert J. Grant November 1923 May 1933 Calvin Coolidge Nellie Tayloe Ross May 1933 April 1953 Franklin D. Roosevelt William H. Brett July 1954 January 1961 Dwight D. Eisenhower Eva Adams October 1961 August 1969 John F. Kennedy Mary Brooks September 1969 February 1977 Richard Nixon Stella Hackel Sims November 1977 April 1981 Jimmy Carter Donna Pope July 1981 August 1991 Ronald Reagan David J. Ryder September 1992 November 1993 George H.W. Bush Philip N. Diehl June 1994 March 2000 Bill Clinton Jay W. Johnson May 2000 August 2001 Henrietta H. Fore August 2001 August 2005 George W. Bush Edmund C. Moy September 2006 January 2011 David J. Ryder April 2018 Incumbent Donald Trump
  Fact 1.0: David Rittenhouse held the office of Director of the Mint from April 1792 to June 1795, appointed by George Washington.
  Fact 1.1: Henry William de Saussure held the office from July 1795 to October 1795.
  Fact 1.2: Elias Boudinot held the office from October 1795 to July 1805.
  Fact 1.3: Robert Patterson held the office from January 1806 to July 1824, appointed by Thomas Jefferson.
  Fact 1.4: Samuel Moore held the office from July 1824 to July 1835, appointed by James Monroe.
  Fact 1.5: Robert M. Patterson held the office from May 1835 to July 1851, appointed by Andrew Jackson.
  Fact 1.6: George Nicholas Eckert held the office from July 1851 to April 1853, appointed by Millard Fillmore.
  Fact 1.7: Thomas M. Pettit held the office from April 1853 to May 1853, appointed by Franklin Pierce.
  Fact 1.8: James Ross Snowden held the office from June 1853 to May 1861.
  Fact 1.9: James Pollock held the office from May 1861 to September 1866, appointed by Abraham Lincoln.
  Fact 1.10: William Millward held the office from October 1866 to April 1867, appointed by Andrew Johnson.
  Fact 1.11: Henry Linderman held the office from April 1867 to May 1869.
  Fact 1.12: James Pollock held the office from May 1869 to March 1873, appointed by Ulysses S. Grant.
  Fact 1.13: Henry Linderman held the office from April 1873 to December 1878.
  Fact 1.14: Horatio C. Burchard held the office from February 1879 to June 1885, appointed by Rutherford B. Hayes.
  Fact 1.15: James P. Kimball held the office from July 1885 to October 1889, appointed by Grover Cleveland.
  Fact 1.16: Edward O. Leech held the office from October 1889 to May 1893, appointed by Benjamin Harrison.
  Fact 1.17: Robert E. Preston held the office from November 1893 to February 1898, appointed by Grover Cleveland.
  Fact 1.18: George E. Roberts held the office from February 1898 to July 1907, appointed by William McKinley.
  Fact 1.19: Frank A. Leach held the office from September 1907 to August 1909, appointed by Theodore Roosevelt.
  Fact 1.20: A. Piatt Andrew held the office from November 1909 to June 1910.
  Fact 1.21: George E. Roberts held the office from July 1910 to November 1914, appointed by William Howard Taft.
  Fact 1.22: Robert W. Woolley held the office from March 1915 to July 1916, appointed by Woodrow Wilson.
  Fact 1.23: F.H. von Engelken held the office from September 1916 to March 1917.
  Fact 1.24: Raymond T. Baker held the office from March 1917 to March 1922.
  Fact 1.25: Frank Edgar Scobey held the office from March 1922 to September 1923, appointed by Warren G. Harding.
  Fact 1.26: Robert J. Grant held the office from November 1923 to May 1933, appointed by Calvin Coolidge.
  Fact 1.27: Nellie Tayloe Ross held the office from May 1933 to April 1953, appointed by Franklin D. Roosevelt.
  Fact 1.28: William H. Brett held the office from July 1954 to January 1961, appointed by Dwight D. Eisenhower.
  Fact 1.29: Eva Adams held the office from October 1961 to August 1969, appointed by John F. Kennedy.
  Fact 1.30: Mary Brooks held the office from September 1969 to February 1977, appointed by Richard Nixon.
  Fact 1.31: Stella Hackel Sims held the office from November 1977 to April 1981, appointed by Jimmy Carter.
  Fact 1.32: Donna Pope held the office from July 1981 to August 1991, appointed by Ronald Reagan.
  Fact 1.33: David J. Ryder held the office from September 1992 to November 1993, appointed by George H.W. Bush.
  Fact 1.34: Philip N. Diehl held the office from June 1994 to March 2000, appointed by Bill Clinton.
  Fact 1.35: Jay W. Johnson held the office from May 2000 to August 2001.
  Fact 1.36: Henrietta H. Fore held the office from August 2001 to August 2005, appointed by George W. Bush.
  Fact 1.37: Edmund C. Moy held the office from September 2006 to January 2011.
  Fact 1.38: David J. Ryder has held the office since April 2018, appointed by Donald Trump.

Retrieved items:
<item 1>
United States two-dollar bill
In 1891 the reverse of the Series of 1890 Treasury Note was redesigned because the treasury felt that it was too `` busy '' which would make it too easy to
counterfeit . More open space was incorporated into the new design . In 1896 , the `` Educational Series '' Silver Certificate was issued . The entire obverse
of the note was covered in artwork with an allegorical figure of science presenting steam and electricity to commerce and manufacture . The reverse of the note
featured portraits of Robert Fulton and Samuel F.B. Morse surrounded by an ornate design that occupied almost the entire note . By 1899 , however , The $2
Silver Certificate was redesigned with a small portrait of George Washington surrounded by allegorical figures representing agriculture and mechanics . Robert
Fulton and Samuel Morse depicted on the reverse of the 1896 $2 ' Educational Series '' Silver Certificate . The final design of the United States ' silver
certificate series featuring George Washington , printed in 1899 . The only large - sized , Federal Reserve Note - like $2 bill was issued in 1918 as a Federal
Reserve Bank Note .
</item 1>

<item 2>
The text is a navigation overview of U.S. currency, including the $2 bill, current coins (1¢–$1), paper bills ($1–$100), and bullion coins. It names the U.S.
Mint’s facilities and the Bureau of Engraving and Printing, and lists related topics such as commemoratives, obsolete and counterfeit currency, coin production,
and U.S. dollar history.
</item 2>

<item 3>
Large denominations of United States currency
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token ( hide )
Obsolete United States currency and coinage Topics United States coinage United States dollar History of the United States dollar Coins Half cent ( 1793 -- 1857
) Fugio Cent ( 1787 ) Large cent ( 1793 -- 1857 ;
</item 3>

<item 4>
Director of the United States Mint
Director of the United States Mint - wikipedia Director of the United States Mint Jump to : navigation , search Seal of the United States Mint . The Director of
the United States Mint is the head of the United States Mint . The position is currently vacant . Since January 20 , 2017 , the senior career official at the
Mint has been Acting Principal Deputy Director David Motl . The office of Director has existed since the creation of the Mint by the Coinage Act of 1792 .
Initially appointed serving at the pleasure of the President of the United States , the Coinage Act of 1873 specified a five - year term for Directors . The
Director operates with general directions provided by the United States Secretary of the Treasury . Since the resignation of Edmund C. Moy in 2011 the mint has
been without an official director . Initially Matthew Rhett Jeppson was nominated by US President Barack Obama to become the mint 's 39th director and was given
the temporary title of principal deputy director , however the nomination was never confirmed by the Senate . Jeppson stepped down as principal deputy director
in January 2017 , being replaced by Acting Principal Deputy Director David Motl .
</item 4>

<item 5>
Vice President of the United States
Vice president of the United States - wikipedia Vice president of the United States Jump to : navigation , search For a list of office - holders , see List of
Vice Presidents of the United States . Vice President of the United States of America Vice Presidential seal Vice Presidential standard Incumbent Mike Pence
since January 20 , 2017 Executive branch of the U.S. government Office of the Vice President Style Mr. Vice President ( Informal ) The Honorable ( Formal ) Mr.
President ( When presiding over Senate ) His Excellency ( In international correspondence ) Member of Cabinet National Security Council President of the U.S.
Senate Residence Number One Observatory Circle Seat Washington , D.C. Appointer Electoral College Term length 4 years Constituting instrument U.S.
</item 5>

<item 6>
The references cover large-denomination U.S. currency, citing numismatic books, the 1861 congressional act, and a Treasury/Bureau of Engraving and Printing
webpage. A 2009 Slate article humorously asks how much cash a corrupt politician could hide in a cereal box, with a comparison to the “Little Tin Box” in the
musical *Fiorello!*.
</item 6>

<item 7>
The list traces U.S. Mint directors from David Rittenhouse (1792–1795) through David J. Ryder (1992–1993), with appointments spanning Washington to George H.W.
Bush. Nellie Tayloe Ross served longest, from 1933 to 1953; Henry Linderman and George E. Roberts each held the post in separate terms. Other directors included
Elias Boudinot, Robert Patterson, James Pollock, and Eva Adams. The provided list
</item 7>

<item 8>
Director of the United States Mint
Woolley March 1915 July 1916 Woodrow Wilson F.H. von Engelken September 1916 March 1917 Raymond T. Baker March 1917 March 1922 Frank Edgar Scobey March 1922
September 1923 Warren G. Harding Robert J. Grant November 1923 May 1933 Calvin Coolidge Nellie Tayloe Ross May 1933 April 1953 Franklin D. Roosevelt William H.
Brett July 1954 January 1961 Dwight D. Eisenhower Eva Adams October 1961 August 1969 John F. Kennedy Mary Brooks September 1969 February 1977 Richard Nixon
Stella Hackel Sims November 1977 April 1981 Jimmy Carter Donna Pope July 1981 August 1991 Ronald Reagan David J. Ryder September 1992 November 1993 George H.W.
</item 8>

<item 9>
Director of the United States Mint
US Mint . Retrieved 13 April 2017 . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Director_of_the_United_States_Mint&oldid=836791366 ''
Categories : Directors of the United States Mint United States Department of the Treasury 1792 establishments in the United States Talk About Wikipedia Add
links This page was last edited on 16 April 2018 , at 21 : 26 . About Wikipedia
</item 9>

<item 10>
Director of the United States Mint
Bush Philip N. Diehl June 1994 March 2000 Bill Clinton Jay W. Johnson May 2000 August 2001 Henrietta H. Fore August 2001 August 2005 George W. Bush Edmund C.
Moy September 2006 January 2011 David J. Ryder April 2018 Incumbent Donald Trump References ( edit ) Jump up ^ About the Mint at usmint.gov ( retrieved 20 April
2015 ) . Jump up ^ Gilkes , Paul ( 23 January 2017 ) . `` Rhett Jeppson leaves U.S. Mint as principal deputy director '' . coinworld.com . Retrieved 13 April
2017 . Jump up ^ `` Director 's Office '' . US Mint . Retrieved 13 April 2017 .
</item 10>

<item 11>
The Smithsonian’s National Numismatic Collection combines Bureau of Engraving and Printing proofs with Treasury-held currency to form a nearly complete type set
of high-denomination U.S. banknotes. Several Compound and Interest Bearing Note types are missing: printed on thin paper in 1861–65, they are exceptionally
rare. Their production predated the BEP’s currency role in the 1870s, making surviving proofs especially valuable.
</item 11>

<item 12>
United States two-dollar bill
National Bank Notes were issued in 1875 and feature a woman unfurling a flag and a big 2 ( Lazy Duce ) on the obverse , the reverse has the king of England
smoking tobacco and an eagle with a shield . The second two - dollar denomination in the silver certificate series printed in 1891 . This note features United
States Secretary of the Treasury William Windom . In 1886 , the first $2 silver certificate with a portrait of United States Civil War General Winfield Scott
Hancock on the left of the obverse was issued . This design went on until 1891 when a new $2 Silver Certificate was issued with a portrait of U.S. Treasury
Secretary William Windom in the center of the obverse . Two - dollar Treasury , or `` Coin '' , Notes were first issued for government purchases of silver
bullion in 1890 from the silver mining industry . The reverse featured large wording of TWO in the center and a numeral 2 to the right surrounded by an ornate
design that occupied almost the entire note .
</item 12>

<item 13>
The $2 United States Note adopted its familiar design in 1869: Thomas Jefferson at left, the Capitol centered, green tinting, and “TREASURY NOTE” on the front.
In 1874, green tinting was removed, a red floral frame around “WASHINGTON, D.C.” was added, and the wording changed to “UNITED STATES NOTE.” The design appeared
in 1875 and 1878 issues; by 1880 the floral frame was removed and serial
</item 13>

<item 14>
Large denominations of United States currency
currency were issued in high - denomination notes across nearly 20 different series dates . The obverse of United States banknotes generally depict either
historical figures , allegorical figures symbolizing significant concepts ( e.g. , liberty , justice ) , or a combination of both . The reverse designs range
from abstract scroll - work with ornate denomination identifiers to reproductions of historical art works . Public versus institutional use ( edit ) Series 1934
gold certificates ( $100 , $1,000 , $10,000 and $100,000 ) were issued after the gold standard was repealed and gold was compulsorily confiscated by order of
President Franklin Roosevelt on March 9 , 1933 ( see United States Executive Order 6102 ) . Thus the series 1934 notes were used only for intragovernmental (
i.e. , Federal Reserve Bank ) transactions and were not issued to the public . This series was discontinued in 1940 . The series 1928 gold certificate reverse
was printed in black and green . See history of the United States dollar .
</item 14>

<item 15>
The references cover the U.S. two-dollar bill, including its continued printing, vending-machine acceptance, and the 2003A series. Sources include Federal
Reserve publications, the U.S. Treasury, and currency-related websites, accessed between 2008 and 2018.
</item 15>

<item 16>
United States two-dollar bill
dollar U.S. Mint Philadelphia San Francisco Denver West Point Bureau of Engraving and Printing Mutilated currency Current coinage Penny ( 1 ¢ ) Nickel ( 5 ¢ )
Dime ( 10 ¢ ) Quarter ( 25 ¢ ) Half dollar ( 50 ¢ ) Dollar ( $1 ) Bullion coinage America the Beautiful Silver Bullion Coins American Buffalo American Gold
Eagle American Platinum Eagle American Silver Eagle American Palladium Eagle Current paper money $1 $2 $5 $10 $20 $50 $100 See also Bicentennial coinage
Commemoratives Early Commemoratives Modern Commemoratives Confederate dollar Large denominations Obsolete denominations Promotional fake denominations
Counterfeit United States currency Mill Coin production In God We Trust E pluribus unum Annuit cœptis Nicknames Replacement banknote Sales tax token Retrieved
from `` https://en.wikipedia.org/w/index.
</item 16>

<item 17>
Director of the United States Mint
Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O. Leech October 1889 May 1893 Benjamin Harrison Robert E. Preston November 1893 February
1898 Grover Cleveland George E. Roberts February 1898 July 1907 William McKinley Frank A. Leach September 1907 August 1909 Theodore Roosevelt A. Piatt Andrew
November 1909 June 1910 William Howard Taft George E. Roberts July 1910 November 1914 Robert W. Woolley March 1915 July 1916 Woodrow Wilson F.H.
</item 17>

<item 18>
Director of the United States Mint
List of Directors of the United States Mint ( edit ) Name Assumed Office Left Office President Appointed By David Rittenhouse April 1792 June 1795 George
Washington Henry William de Saussure July 1795 October 1795 Elias Boudinot October 1795 July 1805 Robert Patterson January 1806 July 1824 Thomas Jefferson
Samuel Moore July 1824 July 1835 James Monroe Robert M. Patterson May 1835 July 1851 Andrew Jackson George Nicholas Eckert July 1851 April 1853 Millard Fillmore
Thomas M. Pettit April 1853 May 1853 Franklin Pierce James Ross Snowden June 1853 May 1861 James Pollock May 1861 September 1866 Abraham Lincoln William
Millward October 1866 April 1867 Andrew Johnson Henry Linderman April 1867 May 1869 James Pollock May 1869 March 1873 Ulysses S. Grant Henry Linderman April
1873 December 1878 Horatio C. Burchard February 1879 June 1885 Rutherford B. Hayes James P. Kimball July 1885 October 1889 Grover Cleveland Edward O.
</item 18>

<item 19>
The Director of the U.S. Mint, established under the Coinage Act of 1792, leads the Mint under the Treasury Secretary’s general direction. A 1873 law set
five-year terms. Edmund C. Moy resigned in 2011; Matthew Rhett Jeppson’s nomination was never confirmed, and David Motl served as acting principal deputy
director from January 2017. The article lists David J. Ryder as director from April 2018.
</item 19>

<item 20>
Vice President of the United States
Senate vice presidential bust collection In fiction Presidents actors Vice Presidents actors Candidates Line of succession U.S. Government Portal Biography
Portal Presidents of the United States Presidential line of succession in the United States of America Vice President ( Mike Pence ) Speaker of the House of
Representatives ( Paul Ryan ) President pro tempore of the Senate ( Orrin Hatch ) Secretary of State ( Mike Pompeo ) Secretary of the Treasury ( Steven Mnuchin
) Secretary of Defense ( Jim Mattis ) Attorney General ( Jeff Sessions ) Secretary of the Interior ( Ryan Zinke ) Secretary of Agriculture ( Sonny Perdue )
Secretary of Commerce ( Wilbur Ross ) Secretary of Labor ( Alex Acosta ) Secretary of Health and Human Services ( Alex Azar ) Secretary of Housing and Urban
Development ( Ben Carson ) Secretary of Transportation ( Elaine Chao ) Secretary of Energy ( Rick Perry ) Secretary of Education ( Betsy DeVos ) Secretary of
Veterans Affairs ( Robert Wilkie ) Secretary of Homeland Security ( Kirstjen Nielsen ) Jump up ^ Although Elaine Chao is the current Secretary of Transportation
, she is not a natural - born citizen ( acquired U.S. citizenship by naturalization ) and thus ineligible for the presidency .
</item 20>
=== END ITEM id=6bfeb398d4575833 ===

=== ITEM id=a1aa25388b01a01b ===
Gold sentences and facts:
Sentence 0: The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.
  Fact 0.0: The Sports Museum is also known as The Sports Museum of New England.
  Fact 0.1: The Sports Museum is a non-profit museum.
  Fact 0.2: The Sports Museum is currently located in the TD Garden.
  Fact 0.3: The TD Garden is in Boston, Massachusetts.
Sentence 1: TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.
  Fact 1.0: TD Garden is often called Boston Garden.
  Fact 1.1: TD Garden is often called "The Garden".
  Fact 1.2: TD Garden is a multi-purpose arena.
  Fact 1.3: TD Garden is in Boston, Massachusetts.
Sentence 2:  It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.
  Fact 2.0: TD Garden opened in 1995.
  Fact 2.1: TD Garden opened as a replacement for the original Boston Garden.
  Fact 2.2: TD Garden has been known as Shawmut Center.
  Fact 2.3: TD Garden has been known as FleetCenter.
  Fact 2.4: TD Garden has been known as TD Banknorth Garden.

Retrieved items:
<item 1>
TD Garden
TD Garden, often called Boston Garden and "The Garden", is a multi-purpose arena in Boston, Massachusetts.

 It is named after its sponsor, TD Bank, a subsidiary of Canada's Toronto-Dominion Bank.

 It opened in 1995 as a replacement for the original Boston Garden and has been known as Shawmut Center, FleetCenter, and TD Banknorth Garden.

 The arena is located directly above the MBTA's North Station.
</item 1>

<item 2>
Rice Northwest Museum of Rocks and Minerals
The Rice Northwest Museum of Rocks and Minerals is a non-profit museum in Hillsboro, Oregon, United States.

 Located just north of the Sunset Highway on the northern edge of Hillsboro, the earth science museum is in the Portland metropolitan area.

 Opened in 1997, the museum’s collections date to the 1930s with the museum housed in a home built to display the rock and mineral collections of the museum
founders.

 The ranch style home is listed on the National Register of Historic Places, the first of its kind listed in Oregon.

 In 2015 the museum became a Smithsonian Affiliate museum.
</item 2>

<item 3>
Stax Museum of American Soul Music
The Stax Museum of American Soul Music is a museum located in Memphis, Tennessee, at 926 East McLemore Avenue, the former location of Stax Records.

 It is operated by Soulsville USA, which also operates the adjacent Stax Music Academy.
</item 3>

<item 4>
Springfield Park (Wigan)
Springfield Park was a multi-purpose stadium in Wigan, Greater Manchester.

 It was the home ground of Wigan Athletic F.C. until the club moved to the new JJB Stadium (now DW Stadium) after the 1998–99 season.

 At its largest, the stadium held 40,000.

 In its 102-year existence the ground only saw 32 years as a Football League venue, 11 years for Wigan Borough F.C. and 21 years for Wigan Athletic FC, before
it was demolished to make way for a housing estate in 1999.
</item 4>

<item 5>
Sports Legends Museum at Camden Yards
Sports Legends Museum at Camden Yards was a non-profit sports museum in Baltimore, Maryland, United States, owned and operated by the Babe Ruth Birthplace &
Museum.

 It opened on May 14, 2005, with the daughter of celebrated baseball player Babe Ruth in attendance.

 After ten years of operation the museum closed abruptly on October 12, 2015 after failing to reach an agreement with the Maryland Stadium Authority for the
continued use of Camden Station.

 The 22000 sqft museum was adjacent to the main gate of Oriole Park at Camden Yards and has artifacts and interactive exhibits profiling Maryland’s sports
history.

 Exhibits included such area teams as the Baltimore Orioles, Baltimore Ravens, Baltimore Colts, Maryland Terrapins, Baltimore Elite Giants, Baltimore Black Sox,
and the Baltimore Blast.
</item 5>

<item 6>
Memphis Sport
Memphis Sport is a sports and fitness magazine featuring articles on local and regional teams, players and events.

 In addition, "Memphis Sport" focuses on health and fitness for an active lifestyle.

 The magazine debuted in Memphis, Tennessee in July 2006.

 Local franchises covered include the University of Memphis Tigers, Memphis Redbirds, Mississippi Riverkings and Tennessee Titans.
</item 6>

<item 7>
Sports Museum of America
The Sports Museum of America (SmA) was the United States' first national sports museum dedicated to the history and cultural significance of sports in America.

 It opened in May 2008 and closed less than nine months later, in February 2009.
</item 7>

<item 8>
Stadio del Ghiaccio Gianmario Scola
Stadio del Ghiaccio Gianmario Scola is an indoor sporting arena in Canazei, Italy.

 The capacity of the arena is 3,500 spectators.

 It is the home arena of the Sportiva Hockey Club Fassa ice hockey team of the Serie A ice hockey league.

 The arena also hosted games during the 1994 World Ice Hockey Championships along with the Forum di Assago in Milan and the PalaOnda in Bolzano.
</item 8>

<item 9>
Fanattic Sports Museum
Fanattic Sports Museum (FSM) is a sports museum, dedicated to various types of sports and located in Ecospace Business Park, New Town, Kolkata, India.

 Established in January 2017, FSM is known as the first sports museum in Kolkata as well as in West Bengal.
</item 9>

<item 10>
Camden Yards Sports Complex
The Camden Yards Sports Complex is located in the center of Baltimore, Maryland.

 The complex is composed of multiple buildings and stadiums including Oriole Park at Camden Yards and M&T Bank Stadium.

 The two stadiums are home to the Baltimore Orioles of Major League Baseball and the Baltimore Ravens of the National Football League.

 The complex still houses the recently closed Sports Legends Museum at Camden Yards (a non-profit museum featuring Maryland sports teams).

 Along with the Sports Legends Museum, the Babe Ruth Birthplace and Museum is located approximately two blocks from the main entrance of Camden Yards at Eutaw
Street.

 Geppi's Entertainment Museum is also located in Camden Station, atop the Sports Legends at Camden Yards.

 The complex is more than museums and stadiums.

 It is a location for community events such as the Dew Tour's Panasonic Open in June 2007 and 2008, the Baltimore Marathon, and the African American Festival
which is held every year.
</item 10>

<item 11>
Estonian Sports Museum
The Estonian Sports and Olympic Museum, founded in 1963 and modernised in 2001, is the largest sports museum in the Baltic states.

 The museum is located on Rüütli street in Tartu, Estonia and the museum has a small outpost in Otepää that concentrates on the Winter sports.

 Before 2016, Estonian Sports and Olympic Museum was named Estonian Sports Museum.
</item 11>

<item 12>
The Sports Museum
The Sports Museum (also known as The Sports Museum of New England) is a non-profit museum currently located in the TD Garden in Boston, Massachusetts.

 The museum was founded in 1977 in nearby Cambridge, Massachusetts before eventually moving to Boston to the Garden, which has been home to Celtics and Bruins
for twenty years.

 The museum's exhibits focus on the history of various sports in the Boston area, including the Boston Bruins, Boston Celtics, Boston Red Sox, New England
Patriots, Boston Marathon, New England Revolution, boxing, college sports, and others.

 The museum features diverse sports memorabilia, curiosities, and life-size sculptures of Bobby Orr, Larry Bird, Carl Yastrzemski and Ted Williams by Rhode
Island sculptor Armand LaMontagne.

 The museum is normally open daily between 10 AM and 4 PM, but may close when an event or game is scheduled in the Garden.

 It is located on a subway stop.
</item 12>

<item 13>
J. Robert Donnelly Husky Heritage Sports Museum
The J. Robert Donnelly Husky Heritage Sports Museum is a public museum located on the University of Connecticut's main campus at Storrs, Connecticut.

 The museum documents and celebrates UConn's intercollegiate athletics.

 Opening its doors on January 19, 2002, the 2,700-square-foot museum was named in honor of benefactor and 1940 Connecticut basketball and football captain J.
Robert (Bob) Donnelly (1971-2005).

 Exhibits include national and regional championship trophies, trading cards, photographs, and various sports memorabilia, as well as a six-screen video wall
replaying moments of triumph for the UConn Huskies.

 A life-size fiberglass sculpture of Jonathan the Husky, UConn's mascot, greets visitors at the museum entrance.

 The Connecticut Basketball Rotunda, featuring NCAA championship trophies and life-size cutouts of Ray Allen and Rebecca Lobo, is among the museum's permanent
exhibits.
</item 13>

<item 14>
Veterans Memorial Stadium (Pago Pago)
Veterans Memorial Stadium is a football stadium located in Pago Pago Park, in Pago Pago, American Samoa.

 The 10,000 capacity venue is one of the smallest stadiums in Oceania, and serves as American Samoa's national stadium.

 It is the home venue of the American Samoa national football team, hosting all of their home games.

 It is currently used mostly for matches in various football codes, such as soccer, rugby league, and the territory's most popular code, American football.
</item 14>

<item 15>
Museum of Jurassic Technology
The Museum of Jurassic Technology is a museum located at 9341 Venice Boulevard in the Palms district of Los Angeles, California.

 It was founded by David Hildebrand Wilson and Diana Drake Wilson (husband and wife) in 1988.
</item 15>

<item 16>
Papa Murphy's Park
Papa Murphy's Park (formerly known as the Cal Expo Multi-Use Sports Field Facility and Bonney Field) is a sports venue located on the grounds of Cal Expo in
Sacramento, California.

 The soccer-specific stadium has a capacity of 11,569 and includes a full-sized (120 x 80 yard) soccer field.

 Papa Murphy's Park is the current home of Sacramento Republic FC soccer team and former home of PRO Rugby team, Sacramento Express.
</item 16>

<item 17>
Jeonju National Museum
Jeonju National Museum is a national museum located in Jeonju, Jeollabuk-do, South Korea.

 It opened on October 26, 1990 as the ninth South Korean national museum.
</item 17>

<item 18>
Vaillant Arena
Vaillant Arena (Eisstadion Davos) is an arena in Davos, Switzerland.

 It is primarily used for ice hockey and is the home arena of HC Davos.

 It holds 7,080 people, of which 3,280 are seated.

 Every year the Spengler Cup is played in this arena.
</item 18>

<item 19>
Smith Fieldhouse
The George Albert Smith Fieldhouse is a 5,000 seat multi-purpose arena in Provo, Utah.

 Built in 1951, it is the home of the Brigham Young University Cougars volleyball teams and most home gymnastics meets.

 It was named for George Albert Smith, the eighth president of The Church of Jesus Christ of Latter-day Saints, who died the year the fieldhouse opened.

 Prior to the Marriott Center opening in 1971 it was home to the basketball teams.

 At that time, the arena held 10,500 people.

 Smith Fieldhouse also has a track and several offices used by BYU's athletic department.
</item 19>

<item 20>
Basketball at the 2015 Pacific Games
Basketball at the 2015 Pacific Games in Port Moresby, Papua New Guinea was held at the BSP Arena and PNG Power Dome on 3–12 July 2015.
</item 20>
=== END ITEM id=a1aa25388b01a01b ===
